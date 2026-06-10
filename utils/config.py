"""
配置管理

从 YAML 文件加载配置，支持环境变量替换。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """单个模型的配置"""

    name: str
    api_base: str = ""
    api_key: str = ""
    model: str = ""
    max_tokens: int = 4096
    timeout: float = 120.0
    type: str = "api"  # "api" = OpenAI 兼容 HTTP；"cli" = 本地命令行（如 codex exec）
    command: str = "codex"  # 仅 type=cli 时使用
    sandbox: str = "read-only"  # 仅 type=cli 时使用


@dataclass
class Config:
    """全局配置"""

    models: dict[str, ModelConfig] = field(default_factory=dict)
    router_model: str = "balanced"
    max_subtasks: int = 10
    routing: dict[str, str] = field(default_factory=lambda: {
        "high": "strong",
        "medium": "balanced",
        "low": "fast",
    })
    fallback_strategy: str = "upgrade"
    max_retries: int = 2
    max_concurrent: int = 5


def load_config(path: str | Path = "config.yaml") -> Config:
    """
    加载配置文件

    支持 ${ENV_VAR} 和 ${ENV_VAR:-default} 格式的环境变量替换。

    Args:
        path: 配置文件路径

    Returns:
        Config 对象

    Raises:
        FileNotFoundError: 配置文件不存在
        ValueError: 配置格式错误
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"配置文件不存在: {path}\n"
            f"请复制 config.example.yaml 为 config.yaml，并通过环境变量提供密钥。"
        )

    with open(path, encoding="utf-8") as f:
        raw = f.read()

    # 环境变量替换：${VAR} 或 ${VAR:-default}
    raw = _substitute_env(raw)

    data = yaml.safe_load(raw)

    if not isinstance(data, dict):
        raise ValueError("配置文件格式错误：顶层应该是 dict")

    # 解析模型配置
    models: dict[str, ModelConfig] = {}
    for name, mcfg in data.get("models", {}).items():
        mtype = mcfg.get("type", "api")
        if mtype == "api" and ("api_base" not in mcfg or "api_key" not in mcfg):
            raise ValueError(f"模型 '{name}' (type=api) 缺少 api_base 或 api_key")
        models[name] = ModelConfig(
            name=name,
            type=mtype,
            api_base=mcfg.get("api_base", ""),
            api_key=mcfg.get("api_key", ""),
            model=mcfg.get("model", ""),
            max_tokens=mcfg.get("max_tokens", 4096),
            timeout=mcfg.get("timeout", 120.0),
            command=mcfg.get("command", "codex"),
            sandbox=mcfg.get("sandbox", "read-only"),
        )

    router_cfg = data.get("router", {})
    dispatcher_cfg = data.get("dispatcher", {})
    routing_cfg = data.get("routing", {})

    return Config(
        models=models,
        router_model=router_cfg.get("model", "balanced"),
        max_subtasks=router_cfg.get("max_subtasks", 10),
        routing={
            "high": routing_cfg.get("high", "strong"),
            "medium": routing_cfg.get("medium", "balanced"),
            "low": routing_cfg.get("low", "fast"),
        },
        fallback_strategy=dispatcher_cfg.get("fallback_strategy", "upgrade"),
        max_retries=dispatcher_cfg.get("max_retries", 2),
        max_concurrent=dispatcher_cfg.get("max_concurrent", 5),
    )


def _substitute_env(text: str) -> str:
    """替换 ${VAR} 或 ${VAR:-default} 格式的环境变量"""

    def replacer(m: re.Match) -> str:
        var = m.group(1)
        default = m.group(2)
        val = os.environ.get(var)
        if val:
            return val
        if default is not None:
            return default
        if val == "":
            return ""
        if val is None:
            # 没找到环境变量且没有默认值，保留原样，后续校验会提示用户。
            return m.group(0)

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}", replacer, text)
