"""Utilities — image encoding, tensor helpers."""

from __future__ import annotations

import base64
import io

import torch


def encode_image_to_base64(image: torch.Tensor, format: str = "png") -> str:
    """Encode a HWC uint8 image tensor to a base64 string.

    Args:
        image: Tensor of shape (H, W, 3), dtype uint8.
        format: Image format ("png" or "jpeg").

    Returns:
        Base64-encoded image string.
    """
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError("Pillow is required for image encoding") from e

    np_image = image.cpu().numpy().astype("uint8")
    pil_image = Image.fromarray(np_image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format.upper())
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
