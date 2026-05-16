"""``BaseTaskGraph`` adapter for the Mental Rotation task + a hard sampler.

State node = world-frame quaternion (wxyz), declared in
:mod:`spatial_gym.figural.mental_rotation.constants` (the shared types module).
Random actions are drawn from the same distribution the VLM random agent
uses (:meth:`MentalRotationVLMEnv.sample_random_action`) — single source of
truth for the action vocabulary.

This file is opt-in for FD; ``mental_rotation_env.py`` only adds the public
``get_states / set_states / commit_states`` overrides on top of the existing
task implementation.

Two entry points exposed:

* :class:`MentalRotationGraph` — graph topology (action / state sampling).
* :class:`MentalRotationNeighborStateDistractorSampler` — opt-in hard-negative
  sampler. Distractors are 1..radius unit steps from GT (visually close).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from spatial_gym.core.dynamics import (
    BaseTaskGraph,
    DistractorSamplerCfg,
    StateDistractorSampler,
    StateNode,
)

from .constants import ACTION_HELP_TEMPLATE, RotationState
from .mental_rotation_env import MentalRotationEnv
from .rotation_utils import build_reachable_map, random_grid_quaternion


class MentalRotationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`MentalRotationEnv`.

    ``sample_action`` is inherited — :class:`MentalRotationVLMEnv.sample_random_action`
    already excludes ``done``, so the default delegation in
    :class:`BaseTaskGraph` covers FD random rollouts directly.
    """

    def __init__(self, env: MentalRotationEnv) -> None:
        super().__init__(env)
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
class NeighborStateDistractorSamplerCfg(DistractorSamplerCfg):
    """Adds ``radius`` (BFS depth from GT) to base distractor cfg."""

    radius: int = 2


class MentalRotationNeighborStateDistractorSampler(StateDistractorSampler):
    """Hard-negative sampler — distractors that are 1..radius unit steps from GT.

    Visually close to GT, so the VLM cannot solve by gross-feature mismatch.
    Swap in via ``ForwardDynamicsMCCfg(sampler_cls=MentalRotationNeighborStateDistractorSampler,
    sampler_cfg=NeighborStateDistractorSamplerCfg(num_distractors=3, radius=2))``.
    """

    cfg: NeighborStateDistractorSamplerCfg

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_state: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        if not isinstance(task_graph, MentalRotationGraph):
            raise TypeError(
                f"{type(self).__name__} only supports MentalRotationGraph, "
                f"got {type(task_graph).__name__}."
            )
        gt_quat = torch.tensor(gt_state.quat, device=task_graph.env.device)
        reachable = build_reachable_map(
            gt_quat, task_graph.env.cfg.rotation_step_deg, self.cfg.radius,
        )

        # Flatten depth-1..radius states; canonicalize via RotationState.from_tensor.
        seen: set[StateNode] = {s, gt_state}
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
                f"NeighborStateDistractorSampler: only {len(candidates)} unique "
                f"neighbors within radius={self.cfg.radius} (need "
                f"{self.cfg.num_distractors}). Increase radius or distractor count."
            )
        rng.shuffle(candidates)
        return candidates[: self.cfg.num_distractors]
