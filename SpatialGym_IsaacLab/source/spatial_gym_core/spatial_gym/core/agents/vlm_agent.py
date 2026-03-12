"""VLM agent protocol and conversation data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class MessageContent:
    """Single content block within a message (text or image)."""

    type: str  # "text" or "image"
    text: str | None = None
    image: np.ndarray | None = None  # (H, W, 3), uint8


@dataclass
class Message:
    """A single message in a conversation."""

    role: str  # "system", "user", or "assistant"
    content: list[MessageContent] = field(default_factory=list)


# A conversation is a sequence of messages
Conversation = list[Message]


@runtime_checkable
class VLMAgent(Protocol):
    """Protocol for VLM agents. Stateless — conversation history is external.

    Implementors must define:
        act(conversations) -> list[str]: return one text action per env.
    """

    def act(self, conversations: list[Conversation]) -> list[str]:
        """Given one conversation per env, return one text action per env.

        Args:
            conversations: List of conversations, one per active env.

        Returns:
            List of text action strings, one per env.
        """
        ...
