"""OpenAI-compatible provider — OpenAI, Gemini, and OpenRouter via chat.completions."""

from __future__ import annotations
from openai import OpenAI
from dataclasses import dataclass

from ...utils import encode_image_to_base64
from ..vlm_agent import Conversation


@dataclass
class OpenAIProvider:
    """Callable provider for OpenAI-compatible chat.completions endpoints.

    Covers native OpenAI, Gemini (via Google's OpenAI-compat endpoint),
    and OpenRouter.
    """

    model: str
    api_key: str
    base_url: str | None = None
    temperature: float = 1.0
    max_completion_tokens: int = 1024
    reasoning_effort: str = ""  # "low" / "medium" / "high" (o-series / Gemini)

    def __call__(self, conversation: Conversation) -> str:
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        kwargs: dict = dict(
            model=self.model,
            messages=_to_chatml(conversation),
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
        )
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        resp = client.chat.completions.create(**kwargs)
        print(resp)
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Conversation → ChatML
# ---------------------------------------------------------------------------


def _to_chatml(conversation: Conversation) -> list[dict]:
    """Convert Conversation to chat.completions message format."""
    messages: list[dict] = []
    for msg in conversation:
        parts: list[dict] = []
        for blk in msg.content:
            if blk.type == "text" and blk.text:
                parts.append({"type": "text", "text": blk.text})
            elif blk.type == "image" and blk.image is not None:
                b64 = encode_image_to_base64(blk.image)
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
        messages.append({"role": msg.role, "content": parts})
    return messages
