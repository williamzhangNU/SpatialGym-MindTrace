"""Image helpers — torch tensor normalization (env-side) and base64 encoding (agent-side)."""

from __future__ import annotations

import base64
import io

import numpy as np
import torch


def to_uint8_rgb(t: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor to ``uint8`` [0, 255]; floats assumed in [0, 1]."""
    if t.dtype == torch.uint8:
        return t
    if t.is_floating_point():
        return (t.clamp(0, 1) * 255).round().to(torch.uint8)
    return t.clamp(0, 255).to(torch.uint8)


def encode_image_to_base64(image: np.ndarray, fmt: str = "png") -> str:
    """Encode a HWC uint8 numpy image to a base64 string.

    Args:
        image: Array of shape (H, W, 3), dtype uint8.
        fmt: Image format ("png" or "jpeg").

    Returns:
        Base64-encoded image string.
    """
    from PIL import Image

    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=fmt.upper())
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
