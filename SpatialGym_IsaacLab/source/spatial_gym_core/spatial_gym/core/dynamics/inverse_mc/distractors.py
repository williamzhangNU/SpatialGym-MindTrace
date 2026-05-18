"""Path distractor sampling for the ID-MC form.

Returns one ``ActionPath`` of fixed length. The sim env owns collision /
dedup; the sampler only emits independent samples. GT context (``s_init``,
``gt_path``, ``gt_end_state``) is passed in so hard-negative subclasses
(perturb-GT-edge, prefix-shared; see ``doc/dynamics/future-enhancements.md``)
can early-reject without re-deriving it.
"""

from __future__ import annotations

import random

from ..base import ActionEdge, ActionPath, BaseTaskGraph, StateNode
from ..mc import DistractorSamplerCfg


class PathDistractorSampler:
    """Base path-distractor sampler — override :py:meth:`sample` for hard-negative strategies."""

    def __init__(self, cfg: DistractorSamplerCfg) -> None:
        self.cfg = cfg

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s_init: StateNode,
        gt_path: ActionPath,
        gt_end_state: StateNode,
        length: int,
        rng: random.Random,
    ) -> ActionPath:
        """Return one ``ActionPath`` of exactly ``length`` edges (GT context unused by random; see module docstring)."""
        raise NotImplementedError


class RandomPathDistractorSampler(PathDistractorSampler):
    """Default sampler: ``length`` independent random edges from ``task_graph.sample_action``."""

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s_init: StateNode,
        gt_path: ActionPath,
        gt_end_state: StateNode,
        length: int,
        rng: random.Random,
    ) -> ActionPath:
        del s_init, gt_path, gt_end_state  # random sampling ignores GT context
        edges: list[ActionEdge] = [
            task_graph.sample_action(env_idx, rng) for _ in range(length)
        ]
        return ActionPath(edges=tuple(edges))
