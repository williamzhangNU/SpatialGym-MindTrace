"""Path distractor sampling for the inverse-MC form.

Returns ``ActionPath`` distractors of a fixed length. The ID-MC sim env owns
collision detection (= rolling out the path and comparing the resulting state
against GT) and per-env path-name dedup; the sampler only emits independent
random samples.
"""

from __future__ import annotations

import random

from ..base import ActionEdge, ActionPath, BaseTaskGraph
from .distractors import DistractorSamplerCfg


class PathDistractorSampler:
    """Base path-distractor sampler — override :py:meth:`sample` for hard-negative strategies."""

    def __init__(self, cfg: DistractorSamplerCfg) -> None:
        self.cfg = cfg

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        length: int,
        rng: random.Random,
    ) -> ActionPath:
        """Return one random ``ActionPath`` of exactly ``length`` edges."""
        raise NotImplementedError


class RandomPathDistractorSampler(PathDistractorSampler):
    """Default sampler: ``length`` independent random edges from ``task_graph.sample_action``."""

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        length: int,
        rng: random.Random,
    ) -> ActionPath:
        edges: list[ActionEdge] = [
            task_graph.sample_action(env_idx, rng) for _ in range(length)
        ]
        return ActionPath(edges=tuple(edges))
