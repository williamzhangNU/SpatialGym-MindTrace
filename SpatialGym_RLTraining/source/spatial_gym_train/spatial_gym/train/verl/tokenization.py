"""Conversation → HF chat / tokenize helper (design §9.4)."""

from __future__ import annotations

from typing import Any

from PIL import Image

from spatial_gym.protocol import Conversation


def conv_to_hf(conv: Conversation) -> tuple[list[dict], list[Image.Image]]:
    """``Conversation`` → (HF chat messages, ordered PIL images).

    HF processors want ``{"type": "image"}`` placeholders inline + pixels via
    ``images=[...]``; we split on the way out.
    """
    messages: list[dict] = []
    images: list[Image.Image] = []
    for msg in conv:
        content: list[dict] = []
        for c in msg.content:
            if c.type == "text":
                content.append({"type": "text", "text": c.text})
            else:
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
    """Tokenize a Conversation with per-image token expansion.

    Two-step path: ``apply_chat_template(tokenize=False)`` → ``processor(text, images=...)``.
    The processor expands each ``<|image_pad|>`` placeholder to ``grid_t × h × w /
    merge²`` tokens once it sees real images. Single-step ``tokenize=True`` emits
    only one placeholder per image, breaking the model's ``get_rope_index``.
    """
    assert hasattr(processor, "image_processor"), "tokenize_convo expects a multimodal processor."
    messages, images = conv_to_hf(conv)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    kwargs: dict[str, Any] = {"text": [text], "return_tensors": None}
    if images:
        kwargs["images"] = images
    out = processor(**kwargs)
    return list(out["input_ids"][0]), images
