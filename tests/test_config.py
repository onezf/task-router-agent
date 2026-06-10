"""配置加载单元测试"""

from __future__ import annotations

from utils.config import _substitute_env, load_config


def test_substitute_env_with_default(monkeypatch):
    monkeypatch.delenv("TASK_ROUTER_TEST_BASE", raising=False)

    text = 'api_base: "${TASK_ROUTER_TEST_BASE:-https://api.example.com/v1}"'

    assert _substitute_env(text) == 'api_base: "https://api.example.com/v1"'


def test_substitute_env_keeps_missing_required(monkeypatch):
    monkeypatch.delenv("TASK_ROUTER_TEST_KEY", raising=False)

    text = 'api_key: "${TASK_ROUTER_TEST_KEY}"'

    assert _substitute_env(text) == 'api_key: "${TASK_ROUTER_TEST_KEY}"'


def test_load_config_generic_template(tmp_path, monkeypatch):
    monkeypatch.setenv("TASK_ROUTER_TEST_KEY", "test-key")
    monkeypatch.setenv("TASK_ROUTER_TEST_MODEL", "test-model")

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
models:
  balanced:
    type: api
    api_base: "${TASK_ROUTER_TEST_BASE:-https://api.example.com/v1}"
    api_key: "${TASK_ROUTER_TEST_KEY}"
    model: "${TASK_ROUTER_TEST_MODEL}"

router:
  model: "balanced"

routing:
  high: "balanced"
  medium: "balanced"
  low: "balanced"
""",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.router_model == "balanced"
    assert config.models["balanced"].api_base == "https://api.example.com/v1"
    assert config.models["balanced"].api_key == "test-key"
    assert config.models["balanced"].model == "test-model"
