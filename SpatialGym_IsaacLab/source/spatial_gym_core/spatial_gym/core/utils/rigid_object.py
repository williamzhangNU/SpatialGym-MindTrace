"""RigidObject pose-writing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject


def write_pose(
    target: RigidObject,
    env_origins: torch.Tensor,
    env_ids: torch.Tensor,
    *,
    pos_local: torch.Tensor | None = None,
    quat: torch.Tensor | None = None,
) -> None:
    """Write a ``(pos, quat)`` pose to sim and reset velocity for the given envs.

    Args:
        target: ``RigidObject`` handle.
        env_origins: ``scene.env_origins`` ``(N, 3)`` tensor.
        env_ids: Long tensor of env indices to write.
        pos_local: Per-env local positions ``(len(env_ids), 3)`` (added to
            ``env_origins[env_ids]``). ``None`` → use ``default_root_state[ids, :3]``.
        quat: Per-env quaternions wxyz ``(len(env_ids), 4)``. ``None`` → identity.
    """
    n = env_ids.shape[0]
    device = env_origins.device

    if pos_local is None:
        pos_local = target.data.default_root_state[env_ids, :3]
    if quat is None:
        quat = torch.zeros(n, 4, device=device)
        quat[:, 0] = 1.0  # identity wxyz

    pose = torch.zeros(n, 7, device=device)
    pose[:, :3] = pos_local + env_origins[env_ids]
    pose[:, 3:7] = quat

    vel = torch.zeros(n, 6, device=device)
    target.write_root_pose_to_sim(pose, env_ids=env_ids)
    target.write_root_velocity_to_sim(vel, env_ids=env_ids)
    target.reset(env_ids=env_ids)
