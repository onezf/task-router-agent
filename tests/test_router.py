"""RouterAgent 单元测试"""

from __future__ import annotations

import json

import pytest

from core.models import Difficulty
from core.router import RouterAgent, RouterError
from models.base import ChatMessage, LLMClient


class FakeLLM(LLMClient):
    """测试用的假 LLM 客户端"""

    name = "fake"

    def __init__(self, response: str):
        self._response = response

    async def chat(self, messages: list[ChatMessage], **kwargs) -> str:
        return self._response


@pytest.fixture
def valid_response() -> str:
    return json.dumps({
        "analysis": "用户管理系统，包含认证和 CRUD",
        "subtasks": [
            {
                "id": "task_001",
                "description": "设计数据库模型",
                "difficulty": "high",
                "depends_on": [],
                "context": "SQLAlchemy + PostgreSQL",
                "estimated_lines": 80,
                "reason": "涉及数据库设计和关系建模",
            },
            {
                "id": "task_002",
                "description": "实现注册接口",
                "difficulty": "low",
                "depends_on": ["task_001"],
                "context": "FastAPI",
                "estimated_lines": 25,
                "reason": "标准 CRUD",
            },
            {
                "id": "task_003",
                "description": "实现 JWT 登录",
                "difficulty": "medium",
                "depends_on": ["task_001"],
                "context": "FastAPI + PyJWT",
                "estimated_lines": 60,
                "reason": "有一定逻辑但模式固定",
            },
        ],
    })


@pytest.mark.asyncio
async def test_plan_basic(valid_response: str):
    """测试基本的任务拆解"""
    llm = FakeLLM(valid_response)
    agent = RouterAgent(llm)

    plan = await agent.plan("帮我写一个用户管理系统")

    assert plan.task_count == 3
    assert plan.analysis == "用户管理系统，包含认证和 CRUD"
    assert plan.get_task("task_001").difficulty == Difficulty.HIGH
    assert plan.get_task("task_002").difficulty == Difficulty.LOW
    assert plan.get_task("task_003").difficulty == Difficulty.MEDIUM


@pytest.mark.asyncio
async def test_plan_topological_order(valid_response: str):
    """测试拓扑排序"""
    llm = FakeLLM(valid_response)
    agent = RouterAgent(llm)

    plan = await agent.plan("test")

    # task_001 无依赖，应该在最前面
    assert plan.execution_order[0] == "task_001"
    # task_002 和 task_003 都依赖 task_001
    assert plan.execution_order.index("task_001") < plan.execution_order.index("task_002")
    assert plan.execution_order.index("task_001") < plan.execution_order.index("task_003")


@pytest.mark.asyncio
async def test_plan_with_markdown_code_block():
    """测试 LLM 输出带 markdown 代码块的情况"""
    raw = '''```json
{
  "analysis": "test",
  "subtasks": [
    {
      "id": "t1",
      "description": "test",
      "difficulty": "low",
      "depends_on": [],
      "context": "",
      "estimated_lines": 10,
      "reason": "simple"
    }
  ]
}
```'''
    llm = FakeLLM(raw)
    agent = RouterAgent(llm)

    plan = await agent.plan("test")
    assert plan.task_count == 1


@pytest.mark.asyncio
async def test_plan_invalid_json():
    """测试无效 JSON 输出"""
    llm = FakeLLM("这不是 JSON")
    agent = RouterAgent(llm)

    with pytest.raises(RouterError, match="无法解析 JSON"):
        await agent.plan("test")


@pytest.mark.asyncio
async def test_plan_circular_dependency():
    """测试循环依赖检测"""
    raw = json.dumps({
        "analysis": "test",
        "subtasks": [
            {
                "id": "a",
                "description": "a",
                "difficulty": "low",
                "depends_on": ["b"],
                "context": "",
                "estimated_lines": 10,
                "reason": "",
            },
            {
                "id": "b",
                "description": "b",
                "difficulty": "low",
                "depends_on": ["a"],
                "context": "",
                "estimated_lines": 10,
                "reason": "",
            },
        ],
    })
    llm = FakeLLM(raw)
    agent = RouterAgent(llm)

    with pytest.raises(RouterError, match="循环依赖"):
        await agent.plan("test")


@pytest.mark.asyncio
async def test_plan_missing_dependency():
    """测试引用不存在的依赖"""
    raw = json.dumps({
        "analysis": "test",
        "subtasks": [
            {
                "id": "a",
                "description": "a",
                "difficulty": "low",
                "depends_on": ["nonexistent"],
                "context": "",
                "estimated_lines": 10,
                "reason": "",
            },
        ],
    })
    llm = FakeLLM(raw)
    agent = RouterAgent(llm)

    with pytest.raises(RouterError, match="不存在"):
        await agent.plan("test")


@pytest.mark.asyncio
async def test_plan_too_many_subtasks():
    """测试子任务数量超限"""
    subtasks = [
        {
            "id": f"t{i}",
            "description": f"task {i}",
            "difficulty": "low",
            "depends_on": [],
            "context": "",
            "estimated_lines": 10,
            "reason": "",
        }
        for i in range(20)
    ]
    raw = json.dumps({"analysis": "test", "subtasks": subtasks})
    llm = FakeLLM(raw)
    agent = RouterAgent(llm, max_subtasks=10)

    with pytest.raises(RouterError, match="超过上限"):
        await agent.plan("test")
