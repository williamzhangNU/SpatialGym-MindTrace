"""DynamicsProvider for the Mental Rotation task.

State node = world-frame quaternion (wxyz). Action edges = the 18 unit-step
rotations ``{turntable, tilt, roll} × {±1, ±2, ±3}`` already supported by
``MentalRotationEnv._pre_physics_step``.

This file is opt-in for FD: ``mental_rotation_env.py`` and ``mental_rotation_env_cfg.py``
are not modified. The provider directly reads/writes ``env._current_quat`` and
calls ``env._write_poses`` — the same buffers the env itself uses, so this is
not a violation of encapsulation but a deliberate same-task split.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from spatial_gym.core.dynamics import ActionEdge

from .constants import ACT_IDX
from .mental_rotation_env import MentalRotationEnv
from .rotation_utils import random_grid_quaternion


# Multipliers used for FD action edges. Excludes 0 (would be NOOP) and matches
# the rotation_step_deg granularity the env was built around.
_MULTIPLIERS: tuple[int, ...] = (-3, -2, -1, 1, 2, 3)
_AXES: tuple[str, ...] = ("turntable", "tilt", "roll")


@dataclass(frozen=True)
class RotationState:
    """StateNode: world-frame quaternion in wxyz order, rounded for hashability.

    Rounding keys to 4 decimals matches the precision of the discrete grid
    (``rotation_step_deg`` is a whole-degree value), so equal grid poses hash
    to the same key even after floating-point drift from quat multiplication.
    """

    quat: tuple[float, float, float, float]

    @classmethod
    def from_tensor(cls, q: torch.Tensor) -> "RotationState":
        # Canonicalize hemisphere (w ≥ 0) to dedupe q vs. -q.
        if q[0].item() < 0:
            q = -q
        return cls(quat=tuple(round(float(x), 4) for x in q))


class MentalRotationDynamics:
    """DynamicsProvider for :class:`MentalRotationEnv`."""

    def __init__(self, env: MentalRotationEnv) -> None:
        self.env = env

    def get_state(self, env_idx: int) -> RotationState:
        return RotationState.from_tensor(self.env._current_quat[env_idx])

    def set_state(self, env_idx: int, s: RotationState) -> None:
        """Update env's quaternion buffer at ``env_idx``. No sim write."""
        self.env._current_quat[env_idx] = torch.tensor(s.quat, device=self.env.device)

    def commit_to_sim(self, env_indices: Sequence[int]) -> None:
        """Flush buffered quats for these envs to the sim. Caller renders next."""
        ids = torch.tensor(list(env_indices), device=self.env.device, dtype=torch.long)
        self.env._write_poses(self.env._current_quat, env_ids=ids)

    def edges(self) -> list[ActionEdge]:
        """All ``axis × ±multiplier`` rotation edges; excludes ``noop`` and ``done``.

        Tensor format matches ``MentalRotationEnv._pre_physics_step``:
        ``(action_index, signed_multiplier)``.
        """
        return [
            ActionEdge(
                name=f"{axis} {m:+d}",
                tensor=(float(ACT_IDX[axis]), float(m)),
            )
            for axis in _AXES
            for m in _MULTIPLIERS
        ]

    def sample_state(self, env_idx: int, rng: random.Random) -> RotationState:
        """Sample a uniformly random grid-aligned quaternion.

        Uses a torch.Generator seeded from ``rng`` for reproducibility — the FD
        wrapper holds one ``random.Random`` whose stream is determined by
        ``cfg.seed``, and we re-derive a torch generator from it on each call.
        """
        gen = torch.Generator(device=self.env.device).manual_seed(rng.randrange(2**31))
        q = random_grid_quaternion(self.env.cfg.rotation_step_deg, self.env.device, gen)
        return RotationState.from_tensor(q)
