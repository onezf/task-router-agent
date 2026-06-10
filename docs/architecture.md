# 架构设计

## 系统总览

```
用户输入
   │
   ▼
┌──────────────────────────────────────────────────────┐
│                    RouterAgent                        │
│                                                      │
│  1. 调用 LLM 拆解任务                                 │
│  2. 为每个子任务打标: difficulty = high/medium/low     │
│  3. 分析依赖关系，输出拓扑排序                         │
│                                                      │
│  输出: TaskPlan                                       │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│                    Dispatcher                         │
│                                                      │
│  按拓扑顺序遍历子任务                                  │
│  根据 difficulty 路由到对应模型                        │
│  失败时: 重试 / 升级模型 / 跳过                        │
│                                                      │
│  输出: ExecutionReport                                │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│                    Aggregator                         │
│                                                      │
│  从模型输出中提取代码文件                              │
│  按路径组织、合并同名文件                              │
│  生成执行摘要                                         │
│                                                      │
│  输出: FinalResult                                    │
└──────────────────────────────────────────────────────┘
```

## 核心组件

### RouterAgent

**职责**：任务拆解 + 难度分类

**关键设计**：
- Prompt 中给**量化标准**（模块数量、代码行数），不给模糊描述
- 给**典型场景举例**，LLM 更擅长模仿例子
- 输出**强制 JSON**，用 Pydantic 校验
- **拓扑排序**自动计算执行顺序

**为什么不用最强模型做路由？**

路由的工作是"分类"而不是"生成代码"。需要的是：
- 稳定的 JSON 输出能力
- 对任务难度的准确理解

不需要最强的推理能力。

### Dispatcher

**职责**：按难度路由 + 执行 + 失败处理

**路由规则**：

```
HIGH   → config.routing.high   (默认: strong)
MEDIUM → config.routing.medium (默认: balanced)
LOW    → config.routing.low    (默认: fast)
```

**失败处理**：

```
执行失败
  │
  ├─ strategy = retry    → 同模型重试
  ├─ strategy = upgrade  → LOW→MEDIUM→HIGH 逐级升级
  └─ strategy = skip     → 标记失败，继续下一个
```

### Aggregator

**职责**：收集结果，组织文件

**文件提取逻辑**：
1. 优先从 ````lang:path` 格式的代码块中提取
2. 没有明确路径时，根据代码内容推断语言，用 `output/{task_id}.{ext}` 命名
3. 同名文件自动合并（追加）

## 数据模型

```python
class Difficulty(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class SubTask(BaseModel):
    id: str                    # 任务 ID
    description: str           # 任务描述
    difficulty: Difficulty     # 难度
    depends_on: list[str]      # 依赖的任务 ID
    context: str               # 上下文信息
    estimated_lines: int       # 预估代码行数
    reason: str                # 判定理由

class TaskPlan(BaseModel):
    analysis: str              # 整体分析
    subtasks: list[SubTask]    # 子任务列表
    execution_order: list[str] # 拓扑排序后的执行顺序

class TaskResult(BaseModel):
    task_id: str
    model_used: str            # 实际使用的模型
    output: str                # 模型输出
    success: bool
    attempts: int              # 尝试次数
    elapsed_seconds: float     # 耗时

class ExecutionReport(BaseModel):
    results: list[TaskResult]
```

## 扩展点

### 添加新模型

任何 OpenAI 兼容的 API 都可以直接使用：

```python
from models import OpenAICompatClient

client = OpenAICompatClient(
    name="new_model",
    api_base="https://api.example.com/v1",
    api_key="your-api-key",
    model="model-name",
)
```

### 自定义路由策略

继承 `RoutingStrategy`：

```python
from strategies import RoutingStrategy
from core.models import Difficulty

class MyStrategy(RoutingStrategy):
    def select_model(self, difficulty: Difficulty) -> str:
        # 你的自定义逻辑
        ...

    def upgrade(self, difficulty: Difficulty) -> Difficulty | None:
        # 你的升级逻辑
        ...
```

### 添加结果校验

在 Dispatcher 的 `on_result` 回调中添加：

```python
def validate_result(result: TaskResult):
    if result.success:
        # 检查代码质量
        if "TODO" in result.output:
            logger.warning("输出包含 TODO")
```
