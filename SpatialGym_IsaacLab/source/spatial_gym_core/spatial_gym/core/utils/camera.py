"""Camera helpers — small wrappers around Isaac Lab camera APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.sensors.camera import TiledCamera


def _to_world(
    env_origins: torch.Tensor,
    local: tuple[float, float, float] | torch.Tensor,
) -> torch.Tensor:
    """``env_origins + local``; broadcasts a length-3 tuple/tensor to per-env."""
    if isinstance(local, torch.Tensor):
        offset = local.to(device=env_origins.device, dtype=env_origins.dtype)
    else:
        offset = torch.tensor(local, device=env_origins.device, dtype=env_origins.dtype)
    return env_origins + offset


def set_camera_view_from_env(
    camera: TiledCamera,
    env_origins: torch.Tensor,
    eye_local: tuple[float, float, float] | torch.Tensor,
    target_local: tuple[float, float, float] | torch.Tensor,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Point ``camera`` at ``target_local`` from ``eye_local`` (both in env-local frame).

    Args:
        camera: Camera sensor with ``set_world_poses_from_view``.
        env_origins: ``(N, 3)`` tensor of per-env origins (typically ``scene.env_origins``).
        eye_local: Eye position in env-local frame; ``(3,)`` tuple/tensor → broadcast,
            ``(N, 3)`` tensor → per-env.
        target_local: Look-at target in env-local frame (same broadcasting rules).
        env_ids: Optional env subset; forwarded to ``set_world_poses_from_view``
            and used to slice ``env_origins``.
    """
    origins = env_origins if env_ids is None else env_origins[env_ids]

    def _slice_local(local: tuple[float, float, float] | torch.Tensor):
        # Per-env (N, 3) tensors must be sliced to match the subset
        if env_ids is None or not isinstance(local, torch.Tensor) or local.ndim < 2:
            return local
        return local[env_ids]

    eye = _to_world(origins, _slice_local(eye_local))
    target = _to_world(origins, _slice_local(target_local))
    if env_ids is None:
        camera.set_world_poses_from_view(eye, target)
    else:
        camera.set_world_poses_from_view(eye, target, env_ids=env_ids)
