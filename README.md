# Task Router Agent

轻量级任务分管 Agent。主模型先把开发任务拆成子任务并评估难度，再按 `high / medium / low` 路由到不同模型执行，最后把结果聚合成文件和摘要。

```text
用户需求 -> RouterAgent 拆解分类 -> Dispatcher 按难度执行 -> Aggregator 聚合结果
```

## Features

- Task planning with structured JSON output validation.
- Difficulty-based routing for strong, balanced, and fast model tiers.
- OpenAI-compatible HTTP model adapter.
- Optional local CLI model adapter.
- Concurrent dispatch with dependency ordering.
- Result aggregation from fenced code blocks into output files.

## Installation

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Configuration

Copy the public template and provide your local secrets through environment variables:

```bash
cp config.example.yaml config.yaml
```

`config.yaml` is intentionally ignored by git. The application supports these placeholder formats:

```text
${ENV_VAR}
${ENV_VAR:-default}
```

Minimal example:

```yaml
models:
  strong:
    type: api
    api_base: "${TASK_ROUTER_STRONG_API_BASE:-https://api.example.com/v1}"
    api_key: "${TASK_ROUTER_STRONG_API_KEY}"
    model: "${TASK_ROUTER_STRONG_MODEL}"
    max_tokens: 8192
    timeout: 180.0

  balanced:
    type: api
    api_base: "${TASK_ROUTER_BALANCED_API_BASE:-https://api.example.com/v1}"
    api_key: "${TASK_ROUTER_BALANCED_API_KEY}"
    model: "${TASK_ROUTER_BALANCED_MODEL}"
    max_tokens: 8192
    timeout: 180.0

  fast:
    type: api
    api_base: "${TASK_ROUTER_FAST_API_BASE:-https://api.example.com/v1}"
    api_key: "${TASK_ROUTER_FAST_API_KEY}"
    model: "${TASK_ROUTER_FAST_MODEL}"
    max_tokens: 4096
    timeout: 120.0

router:
  model: "balanced"
  max_subtasks: 10

routing:
  high: "strong"
  medium: "balanced"
  low: "fast"

dispatcher:
  fallback_strategy: "upgrade"
  max_retries: 2
  max_concurrent: 5
```

You can also copy `.env.example` as a reference for variable names. The app reads environment variables from the current process; it does not auto-load `.env` files.

## Usage

```bash
python main.py "帮我用 FastAPI 写一个用户管理系统，包含注册、登录、权限控制"
```

Show the task plan without executing subtasks:

```bash
python main.py --dry-run "帮我写一个 REST API，包含用户 CRUD 和 JWT 认证"
```

Use another config file:

```bash
python main.py --config my-config.yaml "你的任务描述"
```

Write generated files to a custom directory:

```bash
python main.py --output-dir generated "你的任务描述"
```

## Project Structure

```text
task-router-agent/
├── main.py
├── config.example.yaml
├── pyproject.toml
├── core/
│   ├── aggregator.py
│   ├── dispatcher.py
│   ├── models.py
│   └── router.py
├── models/
│   ├── base.py
│   ├── codex_cli.py
│   └── openai_compat.py
├── strategies/
│   ├── base.py
│   └── default.py
├── utils/
│   └── config.py
├── tests/
└── docs/
```

## Using In Code

```python
import asyncio

from core import Aggregator, Dispatcher, RouterAgent
from models import OpenAICompatClient
from strategies import DefaultRoutingStrategy


async def main():
    client = OpenAICompatClient(
        name="balanced",
        api_base="https://api.example.com/v1",
        api_key="your-api-key",
        model="your-model",
    )

    router = RouterAgent(client)
    strategy = DefaultRoutingStrategy({
        "high": "balanced",
        "medium": "balanced",
        "low": "balanced",
    })
    dispatcher = Dispatcher(clients={"balanced": client}, strategy=strategy)
    aggregator = Aggregator()

    plan = await router.plan("写一个博客系统")
    report = await dispatcher.dispatch(plan)
    result = aggregator.aggregate(report)

    print(result.summary())
    await client.close()


asyncio.run(main())
```

## Tests

```bash
pytest tests/ -v
```

## GitHub Release Checklist

- Keep `config.yaml`, `.env`, generated outputs, caches, and build artifacts out of git.
- Put safe defaults and placeholder variable names in `config.example.yaml`.
- Store provider keys in environment variables or your deployment secret manager.

## License

MIT
