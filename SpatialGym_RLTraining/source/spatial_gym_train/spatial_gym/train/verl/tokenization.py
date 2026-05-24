"""Conversation <-> HF chat / tokenize helpers (design §9.4)."""

from __future__ import annotations

from typing import Any

from PIL import Image
from verl.utils.chat_template import apply_chat_template

from spatial_gym.protocol import Conversation


def conv_to_hf(conv: Conversation) -> tuple[list[dict], list[Image.Image]]:
    """``Conversation`` -> (HF chat messages, ordered PIL images).

    HF processors want ``{"type": "image"}`` placeholders inline + pixels via
    ``images=[...]``. Our ``MessageContent`` carries ``image: np.ndarray`` inline
    so we split + convert here.
    """
    messages: list[dict] = []
    images: list[Image.Image] = []
    for msg in conv:
        content: list[dict] = []
        for c in msg.content:
            if c.type == "text":
                content.append({"type": "text", "text": c.text})
            else:  # "image"
                content.append({"type": "image"})
                images.append(Image.fromarray(c.image))
        messages.append({"role": msg.role, "content": content})
    return messages, images


def tokenize_convo(
    conv: Conversation,
    processor: Any,
    *,
    add_generation_prompt: bool,
) -> tuple[list[int], list[Image.Image]]:
    """Tokenize a whole ``Conversation`` -> (token ids, PIL images for vLLM)."""
    messages, images = conv_to_hf(conv)
    out = apply_chat_template(
        processor, messages, tokenize=True, add_generation_prompt=add_generation_prompt,
    )
    # transformers >=5 returns [[ids]]; older returns [ids].
    ids = out[0] if out and isinstance(out[0], list) else out
    return list(ids), images


def tokenize_last_user(conv: Conversation, processor: Any) -> list[int]:
    """Token-id delta from appending the last user message to ``conv``.

    Fills the ``response_mask=0`` segment between asst turns. Assumes the chat
    template is **prefix-stable** (true for ChatML / Qwen) — asserted at runtime.
    """
    assert conv and conv[-1].role == "user", "expects user-terminated conv"
    full_ids, _ = tokenize_convo(conv, processor, add_generation_prompt=False)
    prefix_ids, _ = tokenize_convo(conv[:-1], processor, add_generation_prompt=False)
    assert full_ids[: len(prefix_ids)] == prefix_ids, "chat template is not prefix-stable"
    return full_ids[len(prefix_ids):]
