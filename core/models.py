"""
核心数据模型

所有组件共享的数据结构，使用 Pydantic 做校验。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Difficulty(StrEnum):
    """任务难度等级"""

    HIGH = "high"  # → 强模型（复杂逻辑、架构、安全）
    MEDIUM = "medium"  # → 中等模型（业务逻辑、API 设计）
    LOW = "low"  # → 轻量模型（CRUD、模板、配置）


class SubTask(BaseModel):
    """子任务定义"""

    id: str = Field(description="任务唯一标识，如 task_001")
    description: str = Field(description="任务描述，具体可执行")
    difficulty: Difficulty = Field(description="难度等级")
    depends_on: list[str] = Field(default_factory=list, description="依赖的任务 ID 列表")
    context: str = Field(default="", description="执行上下文（技术栈、约束等）")
    estimated_lines: int = Field(default=0, description="预计代码行数")
    reason: str = Field(default="", description="判定该难度的理由")


class TaskPlan(BaseModel):
    """任务计划：RouterAgent 的输出"""

    analysis: str = Field(description="对整体任务的简要分析")
    subtasks: list[SubTask] = Field(description="子任务列表")
    execution_order: list[str] = Field(description="按拓扑排序的执行顺序")

    @property
    def task_count(self) -> int:
        return len(self.subtasks)

    def get_task(self, task_id: str) -> SubTask | None:
        for t in self.subtasks:
            if t.id == task_id:
                return t
        return None

    def tasks_by_difficulty(self, difficulty: Difficulty) -> list[SubTask]:
        return [t for t in self.subtasks if t.difficulty == difficulty]


class TaskResult(BaseModel):
    """单个任务的执行结果"""

    task_id: str
    description: str
    model_used: str
    difficulty: Difficulty
    output: str = ""
    success: bool = False
    attempts: int = 1
    error: str | None = None
    elapsed_seconds: float = 0.0


class ExecutionReport(BaseModel):
    """执行报告"""

    results: list[TaskResult] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.success)

    @property
    def total_elapsed(self) -> float:
        return sum(r.elapsed_seconds for r in self.results)

    def model_usage(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.results:
            counts[r.model_used] = counts.get(r.model_used, 0) + 1
        return counts
