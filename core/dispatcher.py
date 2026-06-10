"""
Dispatcher —— 任务调度器

职责：
1. 接收 TaskPlan
2. 按依赖层级分组，同层任务并发执行
3. 根据难度选择对应模型
4. 执行任务，处理失败（重试 / 升级 / 跳过）
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from enum import StrEnum

from models.base import ChatMessage, LLMClient
from strategies.base import RoutingStrategy

from .models import ExecutionReport, SubTask, TaskPlan, TaskResult

logger = logging.getLogger(__name__)


class FallbackStrategy(StrEnum):
    """失败处理策略"""

    RETRY = "retry"  # 同模型重试
    UPGRADE = "upgrade"  # 升级到更强模型
    SKIP = "skip"  # 跳过


# 执行 prompt 模板
EXEC_SYSTEM_PROMPT = """你是一个代码生成助手。根据任务描述生成高质量代码。

## 输出格式要求
- 如果任务需要生成多个文件，每个文件用以下格式的代码块包裹：
  ```语言:文件路径
  代码内容
  ```
  例如:
  ```python:app/models/user.py
  from sqlalchemy import Column, Integer, String

  class User(Base):
      __tablename__ = "users"
      id = Column(Integer, primary_key=True)
  ```

- 如果任务只需要单个文件，也使用上述格式
- 代码块前后不要加多余的解释文字

## 代码质量要求
- 代码完整可运行，不要用省略号或 TODO
- 遵循对应语言的最佳实践和惯用写法
- 包含必要的 import 语句
- 使用有意义的变量名和函数名
- 适当的类型注解（Python）或类型标注（TypeScript）"""


class Dispatcher:
    """
    任务调度器

    按依赖层级分组，同层任务并发执行，根据难度路由到对应模型。
    """

    def __init__(
        self,
        clients: dict[str, LLMClient],
        strategy: RoutingStrategy,
        *,
        fallback: FallbackStrategy = FallbackStrategy.UPGRADE,
        max_retries: int = 2,
        max_concurrent: int = 5,
        on_result: Callable[[TaskResult], None] | None = None,
    ):
        """
        Args:
            clients: 模型客户端字典 {"strong": client, "fast": client, ...}
            strategy: 路由策略
            fallback: 失败处理策略
            max_retries: 最大重试次数
            max_concurrent: 最大并发数
            on_result: 每个任务完成后的回调（用于日志、监控）
        """
        self.clients = clients
        self.strategy = strategy
        self.fallback = fallback
        self.max_retries = max_retries
        self.max_concurrent = max_concurrent
        self.on_result = on_result
        self._semaphore = asyncio.Semaphore(max_concurrent)

    def _build_execution_levels(self, plan: TaskPlan) -> list[list[SubTask]]:
        """
        将子任务按依赖关系分层。

        Level 0: 无依赖的任务
        Level N: 依赖全部在 Level 0..N-1 中已完成的任务

        同层任务可以并发执行。
        """
        task_map = {t.id: t for t in plan.subtasks}
        remaining = set(task_map.keys())
        completed: set[str] = set()
        levels: list[list[SubTask]] = []

        while remaining:
            ready = [
                task_map[tid]
                for tid in remaining
                if all(dep in completed for dep in task_map[tid].depends_on)
            ]
            if not ready:
                raise DispatcherError(
                    f"无法解析执行顺序，剩余任务: {remaining}"
                )
            levels.append(ready)
            for t in ready:
                remaining.discard(t.id)
                completed.add(t.id)

        return levels

    async def dispatch(self, plan: TaskPlan) -> ExecutionReport:
        """
        执行任务计划

        按依赖层级分组，同层任务通过 asyncio.gather 并发执行。

        Args:
            plan: RouterAgent 生成的任务计划

        Returns:
            ExecutionReport: 执行报告
        """
        logger.info(
            "[Dispatcher] 开始执行 %d 个任务 (并发上限: %d)",
            plan.task_count,
            self.max_concurrent,
        )

        report = ExecutionReport()
        levels = self._build_execution_levels(plan)

        for level_idx, level in enumerate(levels):
            logger.info(
                "[Dispatcher] Level %d: %d 个任务 %s",
                level_idx,
                len(level),
                [t.id for t in level],
            )

            coros = [self._execute_with_retry(t) for t in level]
            results = await asyncio.gather(*coros, return_exceptions=True)

            for task, result in zip(level, results, strict=False):
                if isinstance(result, Exception):
                    result = TaskResult(
                        task_id=task.id,
                        description=task.description,
                        model_used="none",
                        difficulty=task.difficulty,
                        success=False,
                        error=str(result),
                    )
                report.results.append(result)
                if self.on_result:
                    self.on_result(result)

        logger.info(
            "[Dispatcher] 执行完成: %d/%d 成功, 耗时 %.1fs",
            report.succeeded,
            report.total,
            report.total_elapsed,
        )

        return report

    async def _execute_with_retry(self, task: SubTask) -> TaskResult:
        """执行单个任务，带信号量限流和失败处理"""
        async with self._semaphore:
            return await self._do_execute(task)

    async def _do_execute(self, task: SubTask) -> TaskResult:
        """实际执行逻辑"""
        current_difficulty = task.difficulty
        attempts = 0
        retries = 0

        while True:
            attempts += 1
            model_name = self.strategy.select_model(current_difficulty)
            client = self._get_client(model_name)

            logger.info(
                "[Dispatcher] %s → %s (%s) 第 %d 次",
                task.id,
                model_name,
                current_difficulty.value,
                attempts,
            )

            start = time.monotonic()
            try:
                output = await self._call_model(client, task)
                elapsed = time.monotonic() - start

                if output and output.strip():
                    logger.info("[Dispatcher] %s 成功 (%.1fs)", task.id, elapsed)
                    return TaskResult(
                        task_id=task.id,
                        description=task.description,
                        model_used=model_name,
                        difficulty=current_difficulty,
                        output=output,
                        success=True,
                        attempts=attempts,
                        elapsed_seconds=elapsed,
                    )
                else:
                    logger.warning("[Dispatcher] %s 输出为空, raw: %s", task.id, repr(output)[:200])

            except Exception as e:
                elapsed = time.monotonic() - start
                logger.error("[Dispatcher] %s 异常 (%.1fs): %s", task.id, elapsed, e)

            # 失败处理
            if self.fallback == FallbackStrategy.RETRY:
                retries += 1
                if retries > self.max_retries:
                    break
                continue

            elif self.fallback == FallbackStrategy.UPGRADE:
                upgraded = self.strategy.upgrade(current_difficulty)
                if upgraded:
                    logger.info(
                        "[Dispatcher] %s 升级: %s → %s",
                        task.id,
                        current_difficulty.value,
                        upgraded.value,
                    )
                    current_difficulty = upgraded
                    retries = 0
                    continue
                retries += 1
                if retries > self.max_retries:
                    break
                continue

            elif self.fallback == FallbackStrategy.SKIP:
                break

        return TaskResult(
            task_id=task.id,
            description=task.description,
            model_used=self.strategy.select_model(current_difficulty),
            difficulty=current_difficulty,
            success=False,
            attempts=attempts,
            error="达到最大重试次数",
        )

    def _get_client(self, model_name: str) -> LLMClient:
        client = self.clients.get(model_name)
        if not client:
            raise DispatcherError(f"未找到模型客户端: {model_name}")
        return client

    async def _call_model(self, client: LLMClient, task: SubTask) -> str:
        """构建 prompt 并调用模型"""
        user_msg = f"## 任务\n{task.description}"
        if task.context:
            user_msg += f"\n\n## 上下文\n{task.context}"
        if task.estimated_lines:
            user_msg += f"\n\n## 预计代码量\n约 {task.estimated_lines} 行"

        messages = [
            ChatMessage("system", EXEC_SYSTEM_PROMPT),
            ChatMessage("user", user_msg),
        ]

        try:
            return await client.chat(messages, temperature=0.3)
        except Exception as e:
            raise DispatcherError(f"[{task.id}] 模型调用失败: {e}") from e


class DispatcherError(Exception):
    """调度错误"""
