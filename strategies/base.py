"""
路由策略基类

定义难度→模型的映射规则。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.models import Difficulty


class RoutingStrategy(ABC):
    """
    路由策略

    决定某个难度的任务应该交给哪个模型。
    """

    @abstractmethod
    def select_model(self, difficulty: Difficulty) -> str:
        """
        根据难度选择模型名

        Args:
            difficulty: 任务难度

        Returns:
            模型名（对应 config 中的 key）
        """
        ...

    @abstractmethod
    def upgrade(self, difficulty: Difficulty) -> Difficulty | None:
        """
        失败时升级难度

        Args:
            difficulty: 当前难度

        Returns:
            升级后的难度，如果已经是最高则返回 None
        """
        ...
