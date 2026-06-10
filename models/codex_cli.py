"""
Codex CLI 客户端

通过 subprocess 调用 `codex exec`（headless 模式），实现 LLMClient 接口。
prompt 经 stdin 传入（`codex exec -`），stdout 即最终回答。

认证：复用 `codex login` 的登录态；也可设置 CODEX_API_KEY 环境变量。
"""

from __future__ import annotations

import asyncio
import logging
import os

from .base import ChatMessage, LLMClient, LLMError

logger = logging.getLogger(__name__)


class CodexCLIClient(LLMClient):
    """
    Codex CLI 客户端

    使用示例：

        client = CodexCLIClient(name="codex", model="gpt-5.2-codex")
        response = await client.chat([ChatMessage("user", "写一个快排")])
    """

    def __init__(
        self,
        name: str,
        *,
        model: str = "",
        command: str = "codex",
        timeout: float = 600.0,
        max_retries: int = 1,
        sandbox: str = "read-only",
    ):
        self.name = name
        self.model = model
        self.command = command
        self.timeout = timeout
        self.max_retries = max_retries
        self.sandbox = sandbox

    def _build_args(self) -> list[str]:
        args = [
            self.command,
            "exec",
            "--skip-git-repo-check",
            "--sandbox", self.sandbox,
        ]
        if self.model:
            args += ["--model", self.model]
        args.append("-")  # prompt 从 stdin 读
        return args

    @staticmethod
    def _flatten(messages: list[ChatMessage]) -> str:
        """codex exec 只接受单段 prompt，把多轮消息拼成一段"""
        parts = []
        for m in messages:
            if m.role == "system":
                parts.append(f"<instructions>\n{m.content}\n</instructions>")
            else:
                parts.append(m.content)
        return "\n\n".join(parts)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        # codex exec 不支持 temperature/max_tokens/json_mode 参数；
        # json_mode 通过追加指令近似实现
        prompt = self._flatten(messages)
        if json_mode:
            prompt += "\n\n只输出一个合法的 JSON 对象，不要输出任何其他文字。"

        last_error: str = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                return await self._run_once(prompt)
            except LLMError as e:
                last_error = str(e)
                logger.warning("[%s] attempt=%d 失败: %s", self.name, attempt, e)

        raise LLMError(
            f"重试 {self.max_retries} 次后仍失败: {last_error}",
            provider=self.name,
        )

    async def _run_once(self, prompt: str) -> str:
        args = self._build_args()
        logger.debug("[%s] 运行: %s", self.name, " ".join(args))

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=os.environ.copy(),
            )
        except FileNotFoundError as err:
            raise LLMError(
                f"找不到命令 '{self.command}'，请先安装 Codex CLI（brew install codex）",
                provider=self.name,
            ) from err

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")),
                timeout=self.timeout,
            )
        except TimeoutError as err:
            proc.kill()
            await proc.wait()
            raise LLMError(
                f"codex exec 超时（>{self.timeout}s），已终止进程",
                provider=self.name,
            ) from err

        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace")[-500:]
            raise LLMError(
                f"codex exec 退出码 {proc.returncode}: {err}",
                provider=self.name,
                status_code=proc.returncode or 1,
            )

        content = stdout.decode("utf-8", errors="replace").strip()
        if not content:
            raise LLMError("codex exec 输出为空", provider=self.name)

        logger.debug("[%s] 响应 %d chars", self.name, len(content))
        return content
