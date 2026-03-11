"""Utilities — image encoding helpers."""

from __future__ import annotations

import base64
import io

import numpy as np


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
