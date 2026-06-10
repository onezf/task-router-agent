"""
Aggregator —— 结果聚合器

收集各模型的输出，按文件组织，生成最终报告。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .models import ExecutionReport, TaskResult

logger = logging.getLogger(__name__)


@dataclass
class FileOutput:
    """单个文件的输出"""

    path: str
    content: str
    source_task: str
    model_used: str


@dataclass
class FinalResult:
    """最终聚合结果"""

    files: dict[str, FileOutput] = field(default_factory=dict)
    report: ExecutionReport | None = None
    analysis: str = ""

    def summary(self) -> str:
        """生成执行摘要"""
        lines: list[str] = []

        if self.analysis:
            lines.append(f"## 任务分析\n{self.analysis}\n")

        if self.report:
            lines.append("## 执行统计")
            lines.append(f"- 总任务: {self.report.total}")
            lines.append(f"- 成功: {self.report.succeeded}")
            lines.append(f"- 失败: {self.report.failed}")
            lines.append(f"- 耗时: {self.report.total_elapsed:.1f}s")

            usage = self.report.model_usage()
            lines.append("\n### 模型调用分布")
            for model, count in usage.items():
                lines.append(f"- {model}: {count} 次")

        lines.append(f"\n## 生成文件 ({len(self.files)})")
        for path, fo in self.files.items():
            lines.append(f"- `{path}` (by {fo.model_used}, task {fo.source_task})")

        return "\n".join(lines)


# 语言名 → 文件扩展名
_LANG_EXT_MAP: dict[str, str] = {
    "python": ".py", "py": ".py",
    "javascript": ".js", "js": ".js", "jsx": ".jsx",
    "typescript": ".ts", "ts": ".ts", "tsx": ".tsx",
    "go": ".go", "golang": ".go",
    "rust": ".rs", "rs": ".rs",
    "java": ".java",
    "sql": ".sql",
    "yaml": ".yaml", "yml": ".yaml",
    "json": ".json",
    "html": ".html", "css": ".css",
    "bash": ".sh", "sh": ".sh", "shell": ".sh",
    "dockerfile": ".Dockerfile",
    "toml": ".toml",
    "markdown": ".md", "md": ".md",
}


class Aggregator:
    """
    结果聚合器

    从模型输出中提取代码文件，按路径组织。

    支持多种代码块格式（按优先级）：
    1. ```lang:path  —— 明确指定语言和路径
    2. ```path.ext   —— 路径含扩展名
    3. ```lang       —— 只有语言，用 task_id 命名
    4. 兜底          —— 整段输出作为一个文件
    """

    # 按优先级排列的正则模式
    _CODE_BLOCK_PATTERNS = [
        # Pattern 1: ```lang:path  or  ```lang: path
        re.compile(r"```(\w+):[ \t]*([^\n]+)\n(.*?)```", re.DOTALL),
        # Pattern 2: ```filepath.ext  (路径含扩展名)
        re.compile(r"```([^\s`]+\.\w+)\n(.*?)```", re.DOTALL),
        # Pattern 3: ```lang  (只有语言标签)
        re.compile(r"```(\w+)\n(.*?)```", re.DOTALL),
    ]

    def aggregate(
        self,
        report: ExecutionReport,
        *,
        analysis: str = "",
    ) -> FinalResult:
        """
        聚合执行结果

        Args:
            report: 调度器的执行报告
            analysis: 任务分析文本

        Returns:
            FinalResult: 聚合后的结果
        """
        logger.info("[Aggregator] 聚合 %d 个任务的结果", report.total)

        final = FinalResult(report=report, analysis=analysis)

        for result in report.results:
            if not result.success:
                logger.warning("[Aggregator] 跳过失败任务 %s", result.task_id)
                continue

            for fo in self._extract_files(result):
                if fo.path in final.files:
                    logger.info("[Aggregator] 合并文件: %s", fo.path)
                    final.files[fo.path].content += "\n\n" + fo.content
                else:
                    final.files[fo.path] = fo

        logger.info("[Aggregator] 聚合完成: %d 个文件", len(final.files))
        return final

    def _extract_files(self, result: TaskResult) -> list[FileOutput]:
        """从模型输出中提取文件，依次尝试多种 pattern"""

        # Pattern 1: ```lang:path
        matches = self._CODE_BLOCK_PATTERNS[0].findall(result.output)
        if matches:
            return [
                FileOutput(
                    path=path.strip(),
                    content=content.strip(),
                    source_task=result.task_id,
                    model_used=result.model_used,
                )
                for lang, path, content in matches
            ]

        # Pattern 2: ```filepath.ext
        matches = self._CODE_BLOCK_PATTERNS[1].findall(result.output)
        if matches:
            return [
                FileOutput(
                    path=path.strip(),
                    content=content.strip(),
                    source_task=result.task_id,
                    model_used=result.model_used,
                )
                for path, content in matches
            ]

        # Pattern 3: ```lang (无路径)
        matches = self._CODE_BLOCK_PATTERNS[2].findall(result.output)
        if matches:
            return [
                FileOutput(
                    path=f"src/{result.task_id}{_LANG_EXT_MAP.get(lang.lower(), '.txt')}",
                    content=content.strip(),
                    source_task=result.task_id,
                    model_used=result.model_used,
                )
                for lang, content in matches
            ]

        # 兜底：整段输出作为一个文件
        ext = self._guess_ext(result.output)
        return [
            FileOutput(
                path=f"src/{result.task_id}{ext}",
                content=result.output,
                source_task=result.task_id,
                model_used=result.model_used,
            )
        ]

    @staticmethod
    def _guess_ext(code: str) -> str:
        """从代码内容猜测文件扩展名"""
        if re.search(r"\bdef \w+\(|import \w+|from \w+ import|class \w+.*:", code):
            return ".py"
        if re.search(r"\bfunction\b|=>|const \w+ =|let \w+ =|var \w+ =", code):
            return ".js"
        if re.search(r"\bfunc \w+|package \w+", code):
            return ".go"
        if re.search(r"\bfn \w+|use \w+::|impl \w+", code):
            return ".rs"
        if re.search(r"\bpublic class\b|import java\.", code):
            return ".java"
        if re.search(r"CREATE TABLE|SELECT |INSERT INTO|ALTER TABLE", code, re.IGNORECASE):
            return ".sql"
        return ".txt"
