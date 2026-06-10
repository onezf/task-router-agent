"""Aggregator 单元测试"""

from __future__ import annotations

import pytest

from core.aggregator import Aggregator
from core.models import Difficulty, ExecutionReport, TaskResult


@pytest.fixture
def aggregator() -> Aggregator:
    return Aggregator()


def test_extract_files_with_explicit_path(aggregator: Aggregator):
    """测试从 ```lang:path 格式的代码块中提取文件"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='''```python:models/user.py
class User:
    pass
```''',
            )
        ]
    )

    final = aggregator.aggregate(report)

    assert "models/user.py" in final.files
    assert "class User" in final.files["models/user.py"].content
    assert final.files["models/user.py"].model_used == "mimo"


def test_extract_lang_no_path(aggregator: Aggregator):
    """测试从 ```lang 格式（无路径）的代码块中提取文件"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='```python\ndef hello():\n    pass\n```',
            )
        ]
    )

    final = aggregator.aggregate(report)
    assert len(final.files) == 1
    path = list(final.files.keys())[0]
    assert path.endswith(".py")
    assert "t1" in path


def test_extract_path_in_fence(aggregator: Aggregator):
    """测试从 ```filepath.ext 格式的代码块中提取文件"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='```models/user.py\nclass User:\n    pass\n```',
            )
        ]
    )

    final = aggregator.aggregate(report)
    assert "models/user.py" in final.files


def test_extract_multiple_files(aggregator: Aggregator):
    """测试从一个输出中提取多个文件"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='''```python:app/main.py
from fastapi import FastAPI
app = FastAPI()
```

```python:app/models.py
from pydantic import BaseModel
class Item(BaseModel):
    name: str
```''',
            )
        ]
    )

    final = aggregator.aggregate(report)
    assert "app/main.py" in final.files
    assert "app/models.py" in final.files
    assert len(final.files) == 2


def test_extract_typescript(aggregator: Aggregator):
    """测试 TypeScript 文件提取"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='```typescript:src/index.ts\nexport const hello = () => "world";\n```',
            )
        ]
    )

    final = aggregator.aggregate(report)
    assert "src/index.ts" in final.files


def test_extract_files_fallback(aggregator: Aggregator):
    """测试没有明确文件名时的回退逻辑"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output="def hello():\n    print('hi')",
            )
        ]
    )

    final = aggregator.aggregate(report)

    assert len(final.files) == 1
    path = list(final.files.keys())[0]
    assert path.endswith(".py")


def test_skip_failed_tasks(aggregator: Aggregator):
    """测试跳过失败的任务"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=False,
                error="timeout",
            ),
            TaskResult(
                task_id="t2",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output="ok",
            ),
        ]
    )

    final = aggregator.aggregate(report)

    assert len(final.files) == 1


def test_merge_same_file(aggregator: Aggregator):
    """测试同名文件合并"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='```python:app.py\nprint("first")\n```',
            ),
            TaskResult(
                task_id="t2",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                output='```python:app.py\nprint("second")\n```',
            ),
        ]
    )

    final = aggregator.aggregate(report)

    assert len(final.files) == 1
    assert "first" in final.files["app.py"].content
    assert "second" in final.files["app.py"].content


def test_summary(aggregator: Aggregator):
    """测试摘要生成"""
    report = ExecutionReport(
        results=[
            TaskResult(
                task_id="t1",
                description="test",
                model_used="mimo",
                difficulty=Difficulty.LOW,
                success=True,
                elapsed_seconds=1.5,
            ),
        ]
    )

    final = aggregator.aggregate(report, analysis="test analysis")
    summary = final.summary()

    assert "test analysis" in summary
    assert "mimo" in summary
