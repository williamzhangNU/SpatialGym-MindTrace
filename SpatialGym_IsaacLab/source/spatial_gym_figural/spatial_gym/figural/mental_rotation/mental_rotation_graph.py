"""``BaseTaskGraph`` adapter for the Mental Rotation task + a hard sampler.

State node = world-frame quaternion (wxyz). Action edges = the 18 unit-step
rotations ``{turntable, tilt, roll} × {±1, ±2, ±3}`` already supported by
``MentalRotationEnv._pre_physics_step``.

This file is opt-in for FD: ``mental_rotation_env.py`` and
``mental_rotation_env_cfg.py`` are not modified. The graph adapter directly
reads/writes ``env._current_quat`` and calls ``env._write_poses`` — the same
buffers the env itself uses, so this is not a violation of encapsulation but a
deliberate same-task split.

Two entry points exposed:

* :class:`MentalRotationGraph` — the task graph (required by FD wrappers).
* :class:`MentalRotationNeighborDistractorSampler` — opt-in hard-negative
  sampler. Distractors are 1..radius unit steps from GT (visually close).
  Swap into ``ForwardDynamicsMCCfg(sampler_cls=...)`` for harder MCQs.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from spatial_gym.core.dynamics import (
    ActionEdge,
    BaseTaskGraph,
    DistractorSampler,
    DistractorSamplerCfg,
    StateNode,
)

from .constants import ACT_IDX
from .mental_rotation_env import MentalRotationEnv
from .rotation_utils import build_reachable_map, random_grid_quaternion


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


class MentalRotationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`MentalRotationEnv`."""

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

        Re-derives a torch generator from the FD wrapper's ``random.Random`` on
        each call so the stream remains deterministic for a given ``cfg.seed``.
        """
        gen = torch.Generator(device=self.env.device).manual_seed(rng.randrange(2**31))
        q = random_grid_quaternion(self.env.cfg.rotation_step_deg, self.env.device, gen)
        return RotationState.from_tensor(q)


# ---------------------------------------------------------------------------
# Hard-negative sampler (opt-in)
# ---------------------------------------------------------------------------


@dataclass
class NeighborDistractorSamplerCfg(DistractorSamplerCfg):
    """Config for :class:`MentalRotationNeighborDistractorSampler`.

    Adds ``radius`` on top of base ``DistractorSamplerCfg`` — distractors are
    drawn from grid poses within ``radius`` unit steps of the GT (BFS depth).
    """

    radius: int = 2


class MentalRotationNeighborDistractorSampler(DistractorSampler):
    """Hard-negative sampler — distractors that are 1..radius unit steps from GT.

    Visually close to GT, so the VLM cannot solve by gross-feature mismatch.
    Swap in via ``ForwardDynamicsMCCfg(sampler_cls=MentalRotationNeighborDistractorSampler,
    sampler_cfg=NeighborDistractorSamplerCfg(num_distractors=3, radius=2))``.
    """

    cfg: NeighborDistractorSamplerCfg

    def __init__(self, cfg: NeighborDistractorSamplerCfg) -> None:
        super().__init__(cfg)

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_next: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        if not isinstance(task_graph, MentalRotationGraph):
            raise TypeError(
                f"{type(self).__name__} only supports MentalRotationGraph, "
                f"got {type(task_graph).__name__}."
            )
        gt_quat = torch.tensor(gt_next.quat, device=task_graph.env.device)
        reachable = build_reachable_map(
            gt_quat, task_graph.env.cfg.rotation_step_deg, self.cfg.radius,
        )

        # Flatten depth-1..radius states; canonicalize via RotationState.from_tensor.
        seen: set[StateNode] = {s, gt_next}
        candidates: list[StateNode] = []
        for d in range(1, self.cfg.radius + 1):
            for quat, _ in reachable.get(d, []):
                cand = RotationState.from_tensor(quat)
                if cand in seen:
                    continue
                seen.add(cand)
                candidates.append(cand)

        if len(candidates) < self.cfg.num_distractors:
            raise RuntimeError(
                f"NeighborDistractorSampler: only {len(candidates)} unique "
                f"neighbors within radius={self.cfg.radius} (need "
                f"{self.cfg.num_distractors}). Increase radius or distractor count."
            )
        rng.shuffle(candidates)
        return candidates[: self.cfg.num_distractors]
