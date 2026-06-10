"""Dispatcher 单元测试"""

from __future__ import annotations

import asyncio
import time

import pytest

from core.dispatcher import Dispatcher, FallbackStrategy
from core.models import Difficulty, SubTask, TaskPlan
from models.base import ChatMessage, LLMClient
from strategies import DefaultRoutingStrategy


class FakeLLM(LLMClient):
    """可配置行为的假 LLM"""

    def __init__(self, name: str, responses: dict[str, str] | None = None, fail: bool = False):
        self.name = name
        self._responses = responses or {}
        self._fail = fail
        self.call_count = 0

    async def chat(self, messages: list[ChatMessage], **kwargs) -> str:
        self.call_count += 1
        if self._fail:
            raise Exception(f"{self.name} 故障")
        return self._responses.get("default", f"# output from {self.name}")


def make_plan() -> TaskPlan:
    return TaskPlan(
        analysis="test",
        subtasks=[
            SubTask(id="t1", description="easy task", difficulty=Difficulty.LOW),
            SubTask(
                id="t2",
                description="hard task",
                difficulty=Difficulty.HIGH,
                depends_on=["t1"],
            ),
        ],
        execution_order=["t1", "t2"],
    )


@pytest.mark.asyncio
async def test_dispatch_basic():
    """测试基本调度"""
    mimo = FakeLLM("mimo")
    strategy = DefaultRoutingStrategy({"high": "mimo", "medium": "mimo", "low": "mimo"})
    dispatcher = Dispatcher(clients={"mimo": mimo}, strategy=strategy)

    plan = make_plan()
    report = await dispatcher.dispatch(plan)

    assert report.total == 2
    assert report.succeeded == 2
    assert mimo.call_count == 2


@pytest.mark.asyncio
async def test_dispatch_dependency_order():
    """测试依赖顺序：有依赖的任务必须在依赖完成后才执行"""
    execution_log: list[str] = []
    original_plan = make_plan()

    class TrackingLLM(LLMClient):
        name = "tracker"

        async def chat(self, messages: list[ChatMessage], **kwargs) -> str:
            for m in messages:
                if "easy task" in m.content:
                    execution_log.append("t1")
                elif "hard task" in m.content:
                    execution_log.append("t2")
            return "ok"

    strategy = DefaultRoutingStrategy({"high": "tracker", "medium": "tracker", "low": "tracker"})
    dispatcher = Dispatcher(clients={"tracker": TrackingLLM()}, strategy=strategy)

    await dispatcher.dispatch(original_plan)

    # t1 必须在 t2 之前
    assert execution_log.index("t1") < execution_log.index("t2")


@pytest.mark.asyncio
async def test_dispatch_concurrent_independent():
    """测试无依赖的任务并发执行"""
    call_times: dict[str, float] = {}

    class TimedLLM(LLMClient):
        name = "timed"

        async def chat(self, messages: list[ChatMessage], **kwargs) -> str:
            desc = messages[-1].content
            tid = "t1" if "task A" in desc else "t2"
            call_times[f"{tid}_start"] = time.monotonic()
            await asyncio.sleep(0.1)
            call_times[f"{tid}_end"] = time.monotonic()
            return "ok"

    plan = TaskPlan(
        analysis="test",
        subtasks=[
            SubTask(id="t1", description="task A", difficulty=Difficulty.LOW),
            SubTask(id="t2", description="task B", difficulty=Difficulty.LOW),
        ],
        execution_order=["t1", "t2"],
    )

    strategy = DefaultRoutingStrategy({"high": "timed", "medium": "timed", "low": "timed"})
    dispatcher = Dispatcher(clients={"timed": TimedLLM()}, strategy=strategy)

    report = await dispatcher.dispatch(plan)

    assert report.succeeded == 2
    # 并发执行：t2 在 t1 结束前就开始了
    assert call_times["t2_start"] < call_times["t1_end"]


@pytest.mark.asyncio
async def test_dispatch_respects_dependency_with_concurrency():
    """测试有依赖的任务在并发模式下仍遵守依赖顺序"""
    execution_order: list[str] = []

    class TrackingLLM(LLMClient):
        name = "tracker"

        async def chat(self, messages: list[ChatMessage], **kwargs) -> str:
            desc = messages[-1].content
            tid = "t1" if "task A" in desc else "t2" if "task B" in desc else "t3"
            execution_order.append(tid)
            await asyncio.sleep(0.01)
            return "ok"

    plan = TaskPlan(
        analysis="test",
        subtasks=[
            SubTask(id="t1", description="task A", difficulty=Difficulty.LOW),
            SubTask(id="t2", description="task B", difficulty=Difficulty.LOW, depends_on=["t1"]),
            SubTask(id="t3", description="task C", difficulty=Difficulty.LOW, depends_on=["t1"]),
        ],
        execution_order=["t1", "t2", "t3"],
    )

    strategy = DefaultRoutingStrategy({"high": "tracker", "medium": "tracker", "low": "tracker"})
    dispatcher = Dispatcher(clients={"tracker": TrackingLLM()}, strategy=strategy)

    await dispatcher.dispatch(plan)

    # t1 必须第一个
    assert execution_order[0] == "t1"
    # t2 和 t3 可以任意顺序，但都在 t1 之后
    assert execution_order.index("t2") > 0
    assert execution_order.index("t3") > 0


def test_build_execution_levels():
    """测试执行层级分组"""
    plan = TaskPlan(
        analysis="test",
        subtasks=[
            SubTask(id="t1", description="a", difficulty=Difficulty.LOW),
            SubTask(id="t2", description="b", difficulty=Difficulty.LOW),
            SubTask(id="t3", description="c", difficulty=Difficulty.LOW, depends_on=["t1"]),
            SubTask(id="t4", description="d", difficulty=Difficulty.LOW, depends_on=["t1", "t2"]),
        ],
        execution_order=["t1", "t2", "t3", "t4"],
    )

    strategy = DefaultRoutingStrategy({"high": "m", "medium": "m", "low": "m"})
    dispatcher = Dispatcher(clients={"m": FakeLLM("m")}, strategy=strategy)

    levels = dispatcher._build_execution_levels(plan)

    assert len(levels) == 2
    # Level 0: t1 和 t2（无依赖）
    level_0_ids = {t.id for t in levels[0]}
    assert level_0_ids == {"t1", "t2"}
    # Level 1: t3 和 t4（依赖已满足）
    level_1_ids = {t.id for t in levels[1]}
    assert level_1_ids == {"t3", "t4"}


@pytest.mark.asyncio
async def test_dispatch_upgrade_on_failure():
    """测试失败时升级模型"""
    weak = FakeLLM("weak", fail=True)
    strong = FakeLLM("strong")

    strategy = DefaultRoutingStrategy({"high": "strong", "medium": "strong", "low": "weak"})
    dispatcher = Dispatcher(
        clients={"weak": weak, "strong": strong},
        strategy=strategy,
        fallback=FallbackStrategy.UPGRADE,
        max_retries=0,
    )

    plan = TaskPlan(
        analysis="test",
        subtasks=[SubTask(id="t1", description="task", difficulty=Difficulty.LOW)],
        execution_order=["t1"],
    )

    report = await dispatcher.dispatch(plan)

    assert report.succeeded == 1
    assert report.results[0].model_used == "strong"


@pytest.mark.asyncio
async def test_dispatch_skip_on_failure():
    """测试跳过策略"""
    fail_llm = FakeLLM("fail", fail=True)

    strategy = DefaultRoutingStrategy({"high": "fail", "medium": "fail", "low": "fail"})
    dispatcher = Dispatcher(
        clients={"fail": fail_llm},
        strategy=strategy,
        fallback=FallbackStrategy.SKIP,
        max_retries=0,
    )

    plan = TaskPlan(
        analysis="test",
        subtasks=[SubTask(id="t1", description="task", difficulty=Difficulty.LOW)],
        execution_order=["t1"],
    )

    report = await dispatcher.dispatch(plan)

    assert report.failed == 1
    assert report.results[0].error == "达到最大重试次数"


@pytest.mark.asyncio
async def test_dispatch_callback():
    """测试回调函数"""
    results_log: list[str] = []

    def on_result(r):
        results_log.append(f"{r.task_id}:{'ok' if r.success else 'fail'}")

    mimo = FakeLLM("mimo")
    strategy = DefaultRoutingStrategy({"high": "mimo", "medium": "mimo", "low": "mimo"})
    dispatcher = Dispatcher(clients={"mimo": mimo}, strategy=strategy, on_result=on_result)

    await dispatcher.dispatch(make_plan())

    assert "t1:ok" in results_log
    assert "t2:ok" in results_log
