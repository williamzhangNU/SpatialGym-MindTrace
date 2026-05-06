"""``BaseTaskGraph`` adapter for the Mental Rotation task + a hard sampler.

State node = world-frame quaternion (wxyz), declared in
:mod:`spatial_gym.figural.mental_rotation.constants` (the shared types module).
Action edges = the 18 unit-step rotations
``{turntable, tilt, roll} × {±1, ±2, ±3}`` already supported by
``MentalRotationEnv._pre_physics_step``.

This file is opt-in for FD; ``mental_rotation_env.py`` only adds the public
``get_states / set_states / commit_states`` overrides on top of the existing
task implementation.

Two entry points exposed:

* :class:`MentalRotationGraph` — graph topology (edges + state sampling).
* :class:`MentalRotationNeighborDistractorSampler` — opt-in hard-negative
  sampler. Distractors are 1..radius unit steps from GT (visually close).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from spatial_gym.core.dynamics import (
    ActionEdge,
    BaseTaskGraph,
    DistractorSampler,
    DistractorSamplerCfg,
    StateNode,
)

from .constants import ACT_IDX, ACTION_HELP_TEMPLATE, RotationState
from .mental_rotation_env import MentalRotationEnv
from .rotation_utils import build_reachable_map, random_grid_quaternion


# Multipliers for FD action edges. Excludes 0 (would be NOOP); matches the
# rotation_step_deg granularity the env was built around.
_MULTIPLIERS: tuple[int, ...] = (-3, -2, -1, 1, 2, 3)
_AXES: tuple[str, ...] = ("turntable", "tilt", "roll")


class MentalRotationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`MentalRotationEnv`."""

    def __init__(self, env: MentalRotationEnv) -> None:
        self.env = env
        # Edge tensor format matches MentalRotationEnv._pre_physics_step:
        # (action_index, signed_multiplier). 18 edges = 3 axes × 6 multipliers.
        self.edges: list[ActionEdge] = [
            ActionEdge(
                name=f"{axis} {m:+d}",
                tensor=(float(ACT_IDX[axis]), float(m)),
            )
            for axis in _AXES
            for m in _MULTIPLIERS
        ]
        self.action_help: str = ACTION_HELP_TEMPLATE.format(
            step_deg=int(env.cfg.rotation_step_deg),
        )

    def sample_state(self, env_idx: int, rng: random.Random) -> RotationState:
        """Sample a uniformly random grid-aligned quaternion (chains determinism via the per-env python rng)."""
        gen = torch.Generator(device=self.env.device).manual_seed(rng.randrange(2**31))
        q = random_grid_quaternion(self.env.cfg.rotation_step_deg, self.env.device, gen)
        return RotationState.from_tensor(q)


# ---------------------------------------------------------------------------
# Hard-negative sampler (opt-in)
# ---------------------------------------------------------------------------


@dataclass
class NeighborDistractorSamplerCfg(DistractorSamplerCfg):
    """Adds ``radius`` (BFS depth from GT) to base distractor cfg."""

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
