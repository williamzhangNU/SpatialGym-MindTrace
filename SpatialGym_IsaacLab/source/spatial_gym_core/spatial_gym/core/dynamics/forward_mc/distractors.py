"""State distractor sampling for the FD-MC form.

Decoupled from graph topology: subclass :class:`StateDistractorSampler` for
hard-negative strategies (see e.g. ``MentalRotationNeighborStateDistractorSampler``).

For path-based distractors used by the inverse-MC form, see
:mod:`spatial_gym.core.dynamics.inverse_mc.distractors`.
"""

from __future__ import annotations

import random

from ..base import BaseTaskGraph, StateNode
from ..mc import DistractorSamplerCfg


class StateDistractorSampler:
    """Base state-distractor sampler — override :py:meth:`sample` for hard-negative strategies."""

    def __init__(self, cfg: DistractorSamplerCfg) -> None:
        self.cfg = cfg

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_state: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        """Return ``cfg.num_distractors`` distinct distractors, all ``≠ s, gt_state``."""
        raise NotImplementedError


class RandomStateDistractorSampler(StateDistractorSampler):
    """Default sampler: random states from ``task_graph.sample_state``, hash-deduped."""

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_state: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        distractors: list[StateNode] = []
        seen: set[StateNode] = {s, gt_state}
        for _ in range(self.cfg.max_resamples):
            if len(distractors) == self.cfg.num_distractors:
                return distractors
            cand = task_graph.sample_state(env_idx, rng)
            if cand in seen:
                continue
            seen.add(cand)
            distractors.append(cand)
        raise RuntimeError(
            f"RandomStateDistractorSampler: only {len(distractors)}/{self.cfg.num_distractors} "
            f"unique distractors after {self.cfg.max_resamples} attempts (env_idx={env_idx})."
        )
