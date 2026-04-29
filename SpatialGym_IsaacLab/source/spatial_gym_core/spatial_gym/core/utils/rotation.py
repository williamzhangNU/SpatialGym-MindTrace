"""Custom quaternion utilities not provided by Isaac Lab.

For standard quaternion ops, import directly from ``isaaclab.utils.math``::

    from isaaclab.utils.math import (
        quat_mul, quat_apply, quat_from_angle_axis,
        quat_error_magnitude, random_orientation,
    )

This module only provides functions that Isaac Lab lacks:
- ``quat_normalize``: re-normalize after repeated multiplications.
- ``random_quaternions``: uniform SO(3) sampling with ``torch.Generator``.
- ``euler_xyz_to_quat``: build static rotations from DCC-style Euler angles
  without importing torch (for use in ``AssetBaseCfg.InitialStateCfg.rot``).
"""

from __future__ import annotations

import math

import torch


def look_at_quat(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Quaternion (wxyz) orienting a -Z-forward frame to look from *eye* toward *target*.

    USD lights (DiskLight, etc.) emit along local -Z, so this gives the
    rotation that aims a light at the target point.

    Args:
        eye: Light position (x, y, z).
        target: Point the light should face (x, y, z).

    Returns:
        Unit quaternion (w, x, y, z).
    """
    dx = target[0] - eye[0]
    dy = target[1] - eye[1]
    dz = target[2] - eye[2]
    inv_len = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
    fx, fy, fz = dx * inv_len, dy * inv_len, dz * inv_len

    # Quaternion rotating (0,0,-1) → (fx,fy,fz):
    #   dot = -fz,  cross = (fy, -fx, 0)
    w = 1.0 - fz
    qx, qy, qz = fy, -fx, 0.0
    inv_norm = 1.0 / math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    return (w * inv_norm, qx * inv_norm, qy * inv_norm, qz * inv_norm)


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


def euler_xyz_to_quat(
    rx_deg: float, ry_deg: float, rz_deg: float,
) -> tuple[float, float, float, float]:
    """Convert intrinsic XYZ Euler angles (degrees) to ``(w, x, y, z)``.

    Used to build static ``AssetBaseCfg.InitialStateCfg.rot`` values from
    DCC-style euler angles without importing torch at config time.

    Args:
        rx_deg: Rotation about X axis in degrees.
        ry_deg: Rotation about Y axis in degrees.
        rz_deg: Rotation about Z axis in degrees.

    Returns:
        Unit quaternion (w, x, y, z) as a 4-tuple of floats.
    """
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    return (
        cx * cy * cz - sx * sy * sz,
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
    )
