"""
默认路由策略

HIGH → 强模型
MEDIUM → 中等模型
LOW → 轻量模型

失败时按 LOW → MEDIUM → HIGH 逐级升级。
"""

from __future__ import annotations

from core.models import Difficulty

from .base import RoutingStrategy


class DefaultRoutingStrategy(RoutingStrategy):
    """
    默认路由策略

    通过配置指定每个难度对应的模型：

        strategy = DefaultRoutingStrategy({
            "high": "strong",
            "medium": "balanced",
            "low": "fast",
        })
    """

    # 升级路径
    _UPGRADE_PATH = {
        Difficulty.LOW: Difficulty.MEDIUM,
        Difficulty.MEDIUM: Difficulty.HIGH,
        Difficulty.HIGH: None,
    }

    def __init__(self, routing: dict[str, str]):
        """
        Args:
            routing: 难度→模型名映射，如 {"high": "strong", "low": "fast"}
        """
        self._routing = routing

    def select_model(self, difficulty: Difficulty) -> str:
        model = self._routing.get(difficulty.value)
        if not model:
            raise ValueError(f"未配置 {difficulty.value} 对应的模型")
        return model

    def upgrade(self, difficulty: Difficulty) -> Difficulty | None:
        return self._UPGRADE_PATH.get(difficulty)
