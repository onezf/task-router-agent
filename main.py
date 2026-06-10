"""
Task Router Agent —— 入口

使用方法：

    # 复制公开模板，设置你的模型环境变量
    cp config.example.yaml config.yaml
    export TASK_ROUTER_FAST_API_KEY="your-key"

    # 运行
    python main.py "帮我用 FastAPI 写一个用户管理系统"
    python main.py --config custom.yaml "你的任务"
    python main.py --dry-run "你的任务"   # 只看拆解结果，不执行
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core import Aggregator, Dispatcher, ExecutionReport, RouterAgent, TaskResult
from core.dispatcher import FallbackStrategy
from core.models import Difficulty, TaskPlan
from models import CodexCLIClient, LLMClient, OpenAICompatClient
from strategies import DefaultRoutingStrategy
from utils import Config, load_config

console = Console()


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def build_clients(config: Config) -> dict[str, LLMClient]:
    """根据配置创建模型客户端"""
    clients: dict[str, LLMClient] = {}
    for name, mcfg in config.models.items():
        if mcfg.type == "cli":
            clients[name] = CodexCLIClient(
                name=name,
                model=mcfg.model,
                command=mcfg.command,
                timeout=mcfg.timeout,
                sandbox=mcfg.sandbox,
            )
        else:
            clients[name] = OpenAICompatClient(
                name=name,
                api_base=mcfg.api_base,
                api_key=mcfg.api_key,
                model=mcfg.model,
                timeout=mcfg.timeout,
                max_tokens=mcfg.max_tokens,
            )
    return clients


def validate_clients(config: Config, clients: dict[str, LLMClient]) -> None:
    """预检 API 模型配置是否完整（CLI 类型模型跳过，认证由 CLI 自己管理）"""
    for name, mcfg in config.models.items():
        if mcfg.type == "cli":
            continue
        missing = [
            field
            for field in ("api_base", "api_key", "model")
            if _is_missing_config_value(getattr(mcfg, field))
        ]
        if missing:
            console.print(
                f"[red]✗ 模型 '{name}' 的配置未设置完整: {', '.join(missing)}。"
                f"请检查 config.yaml 中 '{name}' 引用的环境变量是否已 export。[/red]"
            )
            sys.exit(1)


def _is_missing_config_value(value: str) -> bool:
    return not value or value.startswith("${")


def print_plan(plan: TaskPlan) -> None:
    """打印任务计划"""
    difficulty_style = {
        Difficulty.HIGH: "[bold red]HIGH[/bold red]",
        Difficulty.MEDIUM: "[bold yellow]MEDIUM[/bold yellow]",
        Difficulty.LOW: "[bold green]LOW[/bold green]",
    }

    table = Table(title="任务计划", show_lines=True)
    table.add_column("ID", style="cyan", width=10)
    table.add_column("描述", min_width=30)
    table.add_column("难度", width=8, justify="center")
    table.add_column("依赖", width=12)
    table.add_column("预估行数", width=8, justify="right")
    table.add_column("理由", min_width=20)

    for t in plan.subtasks:
        deps = ", ".join(t.depends_on) if t.depends_on else "-"
        lines = str(t.estimated_lines) if t.estimated_lines else "-"
        table.add_row(
            t.id,
            t.description,
            difficulty_style.get(t.difficulty, t.difficulty.value),
            deps,
            lines,
            t.reason,
        )

    console.print(table)


def print_report(report: ExecutionReport) -> None:
    """打印执行报告"""
    table = Table(title="执行结果")
    table.add_column("任务 ID", style="cyan")
    table.add_column("模型", style="magenta")
    table.add_column("难度")
    table.add_column("状态", justify="center")
    table.add_column("耗时", justify="right")
    table.add_column("尝试次数", justify="right")

    for r in report.results:
        status = "[bold green]✓[/bold green]" if r.success else "[bold red]✗[/bold red]"
        elapsed = f"{r.elapsed_seconds:.1f}s" if r.elapsed_seconds else "-"
        table.add_row(
            r.task_id,
            r.model_used,
            r.difficulty.value,
            status,
            elapsed,
            str(r.attempts),
        )

    console.print(table)
    console.print(
        f"\n[bold]总计[/bold]: {report.succeeded}/{report.total} 成功, "
        f"耗时 {report.total_elapsed:.1f}s"
    )


def handle_result(result: TaskResult) -> None:
    """每个任务完成后的回调"""
    if result.success:
        console.print(
            f"  [green]✓[/green] {result.task_id} → {result.model_used} "
            f"({result.elapsed_seconds:.1f}s)"
        )
    else:
        console.print(
            f"  [red]✗[/red] {result.task_id} → {result.model_used} "
            f"({result.error})"
        )


async def run(
    user_input: str,
    config_path: str = "config.yaml",
    verbose: bool = False,
    dry_run: bool = False,
    output_dir: str = "output",
) -> None:
    """主流程"""
    setup_logging(verbose)
    wall_start = time.monotonic()

    # 1. 加载配置
    try:
        config = load_config(config_path)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    console.print("[green]✓[/green] 配置加载成功")

    # 2. 创建客户端
    clients = build_clients(config)
    validate_clients(config, clients)
    console.print(f"[green]✓[/green] 创建 {len(clients)} 个模型客户端")

    try:
        # 3. 创建组件
        router_llm = clients.get(config.router_model)
        if not router_llm:
            console.print(f"[red]路由模型 {config.router_model} 未配置[/red]")
            sys.exit(1)

        router = RouterAgent(router_llm, max_subtasks=config.max_subtasks)

        strategy = DefaultRoutingStrategy(config.routing)

        dispatcher = Dispatcher(
            clients=clients,
            strategy=strategy,
            fallback=FallbackStrategy(config.fallback_strategy),
            max_retries=config.max_retries,
            max_concurrent=config.max_concurrent,
            on_result=handle_result,
        )

        aggregator = Aggregator()

        # ===== 执行 =====

        # Step 1: 任务拆解
        console.print("\n[bold blue]━━━ Step 1: 任务拆解与分类 ━━━[/bold blue]")
        console.print(Panel(user_input, title="用户输入", border_style="blue"))

        try:
            plan = await router.plan(user_input)
        except Exception as e:
            console.print(f"[red]任务拆解失败: {e}[/red]")
            sys.exit(1)

        print_plan(plan)

        if dry_run:
            console.print("\n[yellow]Dry run 模式 —— 仅展示任务计划，不执行。[/yellow]")
            return

        # Step 2: 执行任务
        console.print("\n[bold blue]━━━ Step 2: 执行任务 ━━━[/bold blue]")
        report = await dispatcher.dispatch(plan)

        # Step 3: 聚合结果
        console.print("\n[bold blue]━━━ Step 3: 结果聚合 ━━━[/bold blue]")
        final = aggregator.aggregate(report, analysis=plan.analysis)

        print_report(report)

        # 保存文件
        out_dir = Path(output_dir)
        for path, fo in final.files.items():
            out = out_dir / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(fo.content, encoding="utf-8")
            console.print(f"[green]✓[/green] 保存: {out}")

        # 输出摘要
        console.print(Panel(final.summary(), title="执行摘要", border_style="green"))

    finally:
        # 清理资源
        for client in clients.values():
            await client.close()

    wall_elapsed = time.monotonic() - wall_start
    console.print(f"\n[bold green]完成！总耗时 {wall_elapsed:.1f}s[/bold green]")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Task Router Agent")
    parser.add_argument("task", help="任务描述")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    parser.add_argument("--dry-run", action="store_true", help="只展示任务计划，不执行")
    parser.add_argument("--output-dir", default="output", help="输出目录")

    args = parser.parse_args()
    asyncio.run(run(args.task, args.config, args.verbose, args.dry_run, args.output_dir))


if __name__ == "__main__":
    main()
