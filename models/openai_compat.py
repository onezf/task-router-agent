"""
OpenAI 兼容格式的 LLM 客户端

适用于：
- OpenAI 兼容的托管 API
- 本地 vLLM / Ollama 部署
- 其他 OpenAI 兼容平台
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .base import ChatMessage, LLMClient, LLMError

logger = logging.getLogger(__name__)


class OpenAICompatClient(LLMClient):
    """
    OpenAI 兼容格式客户端

    通过配置 api_base / api_key / model 即可对接任何 OpenAI 兼容的 API。

    使用示例：

        client = OpenAICompatClient(
            name="balanced",
            api_base="https://api.example.com/v1",
            api_key="your-api-key",
            model="model-name",
        )
        response = await client.chat([ChatMessage("user", "你好")])
    """

    def __init__(
        self,
        name: str,
        api_base: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_tokens: int = 8192,
    ):
        self.name = name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.api_base,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(self.timeout, connect=10.0),
            )
        return self._client

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        client = await self._get_client()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug(
                    "[%s] 请求 attempt=%d, model=%s, messages=%d",
                    self.name,
                    attempt,
                    self.model,
                    len(messages),
                )

                resp = await client.post("/chat/completions", json=payload)

                if resp.status_code != 200:
                    body = resp.text[:500]
                    raise LLMError(
                        f"HTTP {resp.status_code}: {body}",
                        provider=self.name,
                        status_code=resp.status_code,
                    )

                data = resp.json()
                content = data["choices"][0]["message"]["content"]

                logger.debug("[%s] 响应 %d chars", self.name, len(content))
                return content

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_error = e
                logger.warning("[%s] 网络错误 attempt=%d: %s", self.name, attempt, e)
            except (KeyError, IndexError) as e:
                raise LLMError(
                    f"响应格式异常: {e}",
                    provider=self.name,
                ) from e

        raise LLMError(
            f"重试 {self.max_retries} 次后仍失败: {last_error}",
            provider=self.name,
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
