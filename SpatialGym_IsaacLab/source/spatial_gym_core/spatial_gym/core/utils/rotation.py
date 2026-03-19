"""Custom quaternion utilities not provided by Isaac Lab.

For standard quaternion ops, import directly from ``isaaclab.utils.math``::

    from isaaclab.utils.math import (
        quat_mul, quat_apply, quat_from_angle_axis,
        quat_error_magnitude, random_orientation,
    )

This module only provides functions that Isaac Lab lacks:
- ``quat_normalize``: re-normalize after repeated multiplications.
- ``random_quaternions``: uniform SO(3) sampling with ``torch.Generator``.
"""

from __future__ import annotations

import math

import torch


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """Normalize quaternions to unit length (fix drift after repeated multiplications).

    Args:
        q: Quaternions (*, 4) in wxyz order.

    Returns:
        Normalized quaternions, same shape.
    """
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def random_quaternions(
    n: int, device: torch.device, generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample uniform random orientations on SO(3) (Shoemake method).

    Isaac Lab's ``random_orientation`` does not accept a ``torch.Generator``,
    so this implementation is needed for per-env reproducibility.

    Args:
        n: Number of quaternions to sample.
        device: Torch device.
        generator: Optional RNG for reproducibility.

    Returns:
        Quaternions (n, 4) in wxyz order.
    """
    u = torch.rand(n, 3, device=device, generator=generator)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]

    sqrt_u1 = u1.sqrt()
    sqrt_1mu1 = (1.0 - u1).sqrt()
    two_pi_u2 = 2.0 * math.pi * u2
    two_pi_u3 = 2.0 * math.pi * u3

    return torch.stack([
        sqrt_1mu1 * two_pi_u2.sin(),
        sqrt_1mu1 * two_pi_u2.cos(),
        sqrt_u1 * two_pi_u3.sin(),
        sqrt_u1 * two_pi_u3.cos(),
    ], dim=-1)
