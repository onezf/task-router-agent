"""
RouterAgent —— 主 Agent

职责：
1. 理解用户意图
2. 拆解为可独立执行的子任务
3. 为每个子任务评估难度
4. 分析依赖关系，输出执行顺序

核心原则：
- 给规则，不给自由度
- 给例子，不只给抽象描述
- 量化标准（模块数量、代码行数）
"""

from __future__ import annotations

import json
import logging
import re

from models.base import ChatMessage, LLMClient

from .models import Difficulty, SubTask, TaskPlan

logger = logging.getLogger(__name__)

# ============================================================
# System Prompt
# 关键：规则具体化 + 量化标准 + 典型场景举例
# ============================================================

SYSTEM_PROMPT = """你是 TaskRouter，一个任务拆解和分类专家。

## 你的职责
接收用户的开发任务，将其拆解为可独立执行的子任务，并为每个子任务评估难度。

## 难度评估标准

### HIGH（交给强模型处理）
适用于以下任一条件：
- 架构设计、系统设计
- 复杂算法（排序、搜索、动态规划、图算法）
- 安全相关（认证、加密、权限控制、防注入）
- 需要理解 3+ 个模块的关联关系
- 状态机、复杂业务规则引擎
- 预计代码量 > 100 行

典型场景：
- "设计微服务架构" → HIGH
- "实现 JWT + OAuth2 认证系统" → HIGH
- "设计数据库 schema 和表关系" → HIGH
- "实现复杂的权限控制中间件（RBAC/ABAC）" → HIGH
- "实现分布式锁或消息队列消费者" → HIGH

### MEDIUM（交给中等模型处理）
需同时满足：
- 有一定逻辑分支，但模式相对固定
- 需要理解 1-2 个关联模块
- 不涉及核心安全链路
- 预计代码量 30-100 行

典型场景：
- "实现用户列表查询接口（带分页、筛选、排序）" → MEDIUM
- "实现文件上传功能（含校验和存储）" → MEDIUM
- "编写数据导入导出逻辑" → MEDIUM
- "实现 WebSocket 消息推送" → MEDIUM

### LOW（交给轻量模型处理）
需同时满足：
- 线性流程，无复杂分支
- 单文件独立，不依赖其他模块的内部实现
- 模板化、固定模式
- 预计代码量 < 30 行

典型场景：
- "创建用户模型的基本字段定义" → LOW
- "写一个健康检查接口 GET /health" → LOW
- "添加日志配置文件" → LOW
- "写 CRUD 的 Create/Read 接口" → LOW
- "生成数据库 migration 文件" → LOW

## 输出格式
只输出一个 JSON 对象。不要输出任何其他文字、解释、markdown 标记或代码块围栏。
输出必须以 { 开头，以 } 结尾。

{
    "analysis": "对整体任务的简要分析（一句话）",
    "subtasks": [
        {
            "id": "task_001",
            "description": "子任务描述（具体、可执行、一个开发者拿到就能写）",
            "difficulty": "high",
            "depends_on": [],
            "context": "技术栈和约束条件",
            "estimated_lines": 80,
            "reason": "为什么判定为这个难度（一句话）"
        }
    ]
}

## 拆解原则
1. 每个子任务独立可执行 —— 不需要看到其他子任务的代码就能写
2. 依赖关系通过 depends_on 字段表达，不要写进 description
3. 粒度适中：不要拆成 "实现整个系统"，也不要拆成 "写一个 getter"
4. context 要写清楚技术栈（如 FastAPI + SQLAlchemy + PostgreSQL）
5. depends_on 中的 id 必须是本次输出中其他子任务的 id
6. 子任务数量控制在 3-8 个
7. 除非用户明确要求，否则不要拆出"编写测试"子任务
8. 每个子任务的 description 要足够具体，让开发者拿到就能直接写代码
9. description/reason 必须是简洁的陈述句（各不超过 2 句话），禁止写思考过程、
   疑问句或备选方案；遇到不确定的实现细节，直接替用户做一个合理决定并写进 context
10. 所有字符串字段内部不要使用双引号（"），需要引用时用单引号或书名号

## 完整示例

用户输入: "用 FastAPI 写一个待办事项 API"

{
    "analysis": "待办事项 CRUD API，使用 FastAPI + SQLite",
    "subtasks": [
        {
            "id": "task_001",
            "description": "创建 SQLite 数据库模型和 Pydantic schemas，包含 Todo 模型字段",
            "difficulty": "low",
            "depends_on": [],
            "context": "FastAPI + SQLAlchemy + Pydantic",
            "estimated_lines": 40,
            "reason": "标准模型定义，模式固定"
        },
        {
            "id": "task_002",
            "description": "实现 POST /todos 和 GET /todos 两个接口，包含输入校验和分页",
            "difficulty": "medium",
            "depends_on": ["task_001"],
            "context": "FastAPI + SQLAlchemy",
            "estimated_lines": 50,
            "reason": "包含分页逻辑和错误处理"
        },
        {
            "id": "task_003",
            "description": "实现 GET /todos/{id}、PUT /todos/{id}、DELETE /todos/{id} 三个接口",
            "difficulty": "low",
            "depends_on": ["task_001"],
            "context": "FastAPI + SQLAlchemy",
            "estimated_lines": 40,
            "reason": "标准 CRUD 操作，模式固定"
        },
        {
            "id": "task_004",
            "description": "创建 FastAPI 应用入口，注册路由，配置 CORS 和错误处理中间件",
            "difficulty": "low",
            "depends_on": ["task_002", "task_003"],
            "context": "FastAPI",
            "estimated_lines": 25,
            "reason": "应用组装，模板化代码"
        }
    ]
}"""


class RouterAgent:
    """
    主 Agent：任务拆解 + 难度分类

    工作流程：
    1. 接收用户输入
    2. 调用 LLM 进行结构化拆解
    3. 解析并校验输出
    4. 返回 TaskPlan
    """

    def __init__(self, llm: LLMClient, *, max_subtasks: int = 10):
        self.llm = llm
        self.max_subtasks = max_subtasks

    async def plan(self, user_input: str) -> TaskPlan:
        """
        分析用户任务，生成任务计划

        Args:
            user_input: 用户的自然语言任务描述

        Returns:
            TaskPlan: 结构化的任务计划

        Raises:
            RouterError: 路由失败
        """
        logger.info("[Router] 收到任务: %s", user_input[:100])

        # 1. 调用 LLM
        messages = [
            ChatMessage("system", SYSTEM_PROMPT),
            ChatMessage("user", user_input),
        ]
        raw = await self.llm.chat(messages, temperature=0.2, json_mode=True)
        logger.debug("[Router] LLM 原始输出: %s", raw[:500])

        # 2. 解析 JSON（失败时带错误信息重试一次）
        try:
            data = self._parse_json(raw)
        except RouterError as e:
            logger.warning("[Router] JSON 解析失败，重试一次: %s", str(e)[:200])
            messages.append(ChatMessage("assistant", raw))
            messages.append(ChatMessage(
                "user",
                f"你的输出不是合法 JSON（错误: {e}）。"
                "重新输出完整的 JSON，注意：字符串字段内不要包含双引号和思考过程。",
            ))
            raw = await self.llm.chat(messages, temperature=0.2, json_mode=True)
            data = self._parse_json(raw)

        # 3. 构建 TaskPlan
        subtasks = [
            SubTask(
                id=t["id"],
                description=t["description"],
                difficulty=Difficulty(t["difficulty"]),
                depends_on=t.get("depends_on", []),
                context=t.get("context", ""),
                estimated_lines=t.get("estimated_lines", 0),
                reason=t.get("reason", ""),
            )
            for t in data["subtasks"]
        ]

        execution_order = self._topological_sort(subtasks)

        plan = TaskPlan(
            analysis=data.get("analysis", ""),
            subtasks=subtasks,
            execution_order=execution_order,
        )

        # 4. 校验
        self._validate(plan)

        logger.info(
            "[Router] 生成计划: %d 个子任务 (HIGH=%d MEDIUM=%d LOW=%d)",
            plan.task_count,
            len(plan.tasks_by_difficulty(Difficulty.HIGH)),
            len(plan.tasks_by_difficulty(Difficulty.MEDIUM)),
            len(plan.tasks_by_difficulty(Difficulty.LOW)),
        )

        return plan

    @staticmethod
    def _parse_json(raw: str) -> dict:
        """从 LLM 输出中提取 JSON"""
        text = raw.strip()

        # 尝试提取 markdown 代码块
        m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
        if m:
            text = m.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise RouterError(f"无法解析 JSON: {e}\n原始输出: {raw[:500]}") from e

    @staticmethod
    def _topological_sort(subtasks: list[SubTask]) -> list[str]:
        """
        拓扑排序，计算合法的执行顺序

        使用三色标记法检测循环依赖：
        - 白色（未访问）：还没处理
        - 灰色（访问中）：在当前递归路径上
        - 黑色（已完成）：所有依赖都已处理

        如果在访问过程中遇到灰色节点，说明存在循环依赖。
        """
        task_map = {t.id: t for t in subtasks}
        white, gray, black = 0, 1, 2
        color: dict[str, int] = {t.id: white for t in subtasks}
        order: list[str] = []

        def visit(tid: str) -> None:
            if color[tid] == black:
                return
            if color[tid] == gray:
                raise RouterError(f"存在循环依赖，涉及节点: {tid}")
            color[tid] = gray
            task = task_map.get(tid)
            if task:
                for dep in task.depends_on:
                    if dep not in task_map:
                        raise RouterError(f"任务 {tid} 依赖的 {dep} 不存在")
                    visit(dep)
            color[tid] = black
            order.append(tid)

        for t in subtasks:
            visit(t.id)
        return order

    def _validate(self, plan: TaskPlan) -> None:
        """校验任务计划的合法性"""
        if plan.task_count > self.max_subtasks:
            raise RouterError(f"子任务数量 ({plan.task_count}) 超过上限 ({self.max_subtasks})")

        if plan.task_count == 0:
            raise RouterError("子任务数量为 0")

        # 检查依赖引用
        ids = {t.id for t in plan.subtasks}
        for t in plan.subtasks:
            for dep in t.depends_on:
                if dep not in ids:
                    raise RouterError(f"任务 {t.id} 依赖的 {dep} 不存在")

        # 检查拓扑排序完整性（检测循环依赖）
        if len(plan.execution_order) != len(plan.subtasks):
            raise RouterError("存在循环依赖")


class RouterError(Exception):
    """路由错误"""
