"""Anthropic provider — native SDK for Claude models."""

from __future__ import annotations
from anthropic import Anthropic
from dataclasses import dataclass


from ...utils import encode_image_to_base64
from ..vlm_agent import Conversation


@dataclass
class AnthropicProvider:
    """Callable provider for the Anthropic Messages API.

    Supports extended thinking via ``thinking_budget_tokens > 0``.
    """

    model: str
    api_key: str
    temperature: float = 1.0
    max_tokens: int = 1024
    thinking_budget_tokens: int = 512  # >0 enables extended thinking

    def __call__(self, conversation: Conversation) -> str:
        client = Anthropic(api_key=self.api_key)
        system, messages = _to_anthropic(conversation)
        kwargs: dict = dict(
            model=self.model,
            system=system,
            messages=messages,
            max_tokens=self.max_tokens,
        )
        if self.thinking_budget_tokens > 0:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }
            # Temperature must be 1 when extended thinking is enabled.
            kwargs["temperature"] = 1
        else:
            kwargs["temperature"] = self.temperature
        resp = client.messages.create(**kwargs)
        # With thinking enabled, response may contain thinking + text blocks.
        print(resp)
        for block in resp.content:
            if block.type == "text":
                return block.text
        return ""


# ---------------------------------------------------------------------------
# Conversation → Anthropic format
# ---------------------------------------------------------------------------


def _to_anthropic(conversation: Conversation) -> tuple[str, list[dict]]:
    """Convert Conversation to Anthropic format.

    Returns:
        (system_text, messages) — system role is extracted to the top-level
        ``system`` parameter required by the Anthropic API.
    """
    system_parts: list[str] = []
    messages: list[dict] = []
    for msg in conversation:
        if msg.role == "system":
            system_parts.extend(b.text for b in msg.content if b.type == "text" and b.text)
            continue
        parts: list[dict] = []
        for blk in msg.content:
            if blk.type == "text" and blk.text:
                parts.append({"type": "text", "text": blk.text})
            elif blk.type == "image" and blk.image is not None:
                parts.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": encode_image_to_base64(blk.image),
                    },
                })
        messages.append({"role": msg.role, "content": parts})
    return "\n".join(system_parts), messages
