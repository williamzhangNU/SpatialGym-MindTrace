"""VLM agent protocol and conversation data types.

Definitions live in :mod:`spatial_gym.protocol` — the pure-Python contract layer
shared with ``spatial_gym.train``. This module re-exports them so existing
``from spatial_gym.core.agents.vlm_agent import Conversation`` imports continue
to work unchanged.
"""

from __future__ import annotations

from spatial_gym.protocol import Conversation, Message, MessageContent, VLMAgent

__all__ = ["Conversation", "Message", "MessageContent", "VLMAgent"]
