"""
LLM 客户端基类

定义统一的 LLM 调用接口。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ChatMessage:
    """聊天消息"""

    role: str  # "system" | "user" | "assistant"
    content: str


class LLMClient(ABC):
    """
    LLM 客户端抽象基类

    所有模型适配器都实现这个接口。
    """

    name: str = "base"

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        """
        调用 LLM 的 chat 接口

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大输出 token 数
            json_mode: 是否强制 JSON 输出

        Returns:
            模型的文本输出

        Raises:
            LLMError: 调用失败
        """
        ...

    async def close(self) -> None:
        """释放资源"""
        return None


class LLMError(Exception):
    """LLM 调用错误"""

    def __init__(self, message: str, *, provider: str = "", status_code: int = 0):
        self.provider = provider
        self.status_code = status_code
        super().__init__(message)
