"""Sim-layer FD-MC env — wraps a ``BaseSpatialEnv`` + ``BaseTaskGraph``.

Distractor strategy: GT path is rolled out on the real env (with retry against
mid-rollout failures); distractors are pure state samples rendered offline.
``D + 2`` renders per reset (initial + GT-final + D distractor batches).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..base import ActionPath, BaseTaskGraph, StateNode
from ..mc import BaseDynamicsMCEnv, ForwardMCQuestion
from .distractors import StateDistractorSampler
from .cfg import ForwardDynamicsMCCfg
from .metrics import ForwardDynamicsMCMetrics

if TYPE_CHECKING:
    from ...base_env import BaseSpatialEnv


class ForwardDynamicsMCEnv(BaseDynamicsMCEnv):
    """Sim-layer FD-MC wrapper — ``reset() → list[ForwardMCQuestion]``."""

    def __init__(
        self,
        env: BaseSpatialEnv,
        task_graph: BaseTaskGraph,
        cfg: ForwardDynamicsMCCfg,
    ) -> None:
        super().__init__(env, task_graph, rng_namespace="forward_dynamics_mc")
        self.cfg = cfg
        self.sampler: StateDistractorSampler = cfg.sampler_cls(cfg.sampler_cfg)
        self._questions: list[ForwardMCQuestion] = []

    def create_metrics(self) -> ForwardDynamicsMCMetrics:
        return ForwardDynamicsMCMetrics()

    def episode_info(self) -> dict:
        if not self._questions:
            return {}
        return {
            "correct_index": [q.correct_index for q in self._questions],
            "action_name": [q.action.name for q in self._questions],
            "num_choices": [len(q.candidate_images) for q in self._questions],
            "valid": [q.valid for q in self._questions],
        }

    # -- Episode construction --

    def reset(self) -> list[ForwardMCQuestion]:
        self.env.reset()
        n = self.num_envs
        lo, hi = self.cfg.path_length_range

        # 1. Initial states; render #1.
        s_inits = [self.task_graph.sample_state(i, self._rngs[i]) for i in range(n)]
        initial_imgs = self._render_states(s_inits)

        # 2. GT rollout with retry; render #2 (capture_img=True picks up the final scene).
        lengths = [self._rngs[i].randint(lo, hi) for i in range(n)]
        gt_paths_l, gt_states_l, gt_imgs, gt_counts = self._sample_and_rollout_with_retry(
            s_inits, lengths, self._sample_action_path, capture_img=True,
        )
        gt_paths = [pl[0] for pl in gt_paths_l]
        gt_states = [sl[0] for sl in gt_states_l]
        valid = [c == 1 for c in gt_counts]

        # 3. Distractor states (pure samples, no rollout); D batched renders.
        distractors = [
            self._sample_distractor_states(i, s_inits[i], gt_states[i])
            for i in range(n)
        ]
        distractor_imgs = self._render_distractor_slots(distractors)

        # 4. Assemble.
        self._questions = [
            self._build_question(
                i, initial_imgs[i], gt_paths[i], gt_states[i],
                gt_imgs[i], distractors[i], distractor_imgs, valid[i],
            )
            for i in range(n)
        ]
        return self._questions

    # -- Pipeline helpers --

    def _sample_distractor_states(
        self, env_idx: int, s_init: StateNode, gt_state: StateNode,
    ) -> list[StateNode]:
        """Per-env distractor states via the configured ``StateDistractorSampler`` (analogue to ID's ``_sample_distractor_path``)."""
        return self.sampler.sample(
            self.task_graph, env_idx, s_init, gt_state, self._rngs[env_idx],
        )

    def _render_distractor_slots(
        self, distractors: list[list[StateNode]],
    ) -> list[np.ndarray]:
        """Render slot-by-slot batched over envs (``D`` total passes, not ``D×N``)."""
        D = self.cfg.sampler_cfg.num_distractors
        return [self._render_states([distractors[i][d] for i in range(self.num_envs)]) for d in range(D)]

    def _build_question(
        self,
        env_idx: int,
        initial_img: np.ndarray,
        action: ActionPath,
        gt_state: StateNode,
        gt_img: np.ndarray,
        distractors: list[StateNode],
        distractor_imgs: list[np.ndarray],
        valid: bool,
    ) -> ForwardMCQuestion:
        """Shuffle ``[gt, *distractors]`` and assemble one question (GT pre-shuffle at idx 0)."""
        states = [gt_state, *distractors]
        imgs = [gt_img, *(d_imgs[env_idx] for d_imgs in distractor_imgs)]
        order = list(range(len(states)))
        self._rngs[env_idx].shuffle(order)
        return ForwardMCQuestion(
            initial_image=initial_img,
            action=action,
            candidate_images=[imgs[j] for j in order],
            candidate_states=[states[j] for j in order],
            correct_index=order.index(0),
            valid=valid,
        )
