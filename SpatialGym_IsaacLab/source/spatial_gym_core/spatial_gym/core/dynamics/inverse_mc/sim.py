"""Sim-layer ID-MC env — wraps a ``BaseSpatialEnv`` + ``BaseTaskGraph``.

GT path: 1-slot sample-and-rollout-with-retry. Distractor: ``D``-slot
sample-and-rollout-with-retry with an ``accept_fn`` closure that rejects
collisions with the GT end-state and duplicate-name paths within each env.
Exactly 2 renders total (initial + GT final) regardless of ``D``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..base import ActionPath, BaseTaskGraph, StateNode
from ..mc import BaseDynamicsMCEnv, InverseMCQuestion
from .cfg import InverseDynamicsMCCfg
from .distractors import PathDistractorSampler
from .metrics import InverseDynamicsMCMetrics

if TYPE_CHECKING:
    from ...base_env import BaseSpatialEnv


class InverseDynamicsMCEnv(BaseDynamicsMCEnv):
    """Sim-layer ID-MC wrapper — ``reset() → list[InverseMCQuestion]``."""

    def __init__(
        self,
        env: BaseSpatialEnv,
        task_graph: BaseTaskGraph,
        cfg: InverseDynamicsMCCfg,
    ) -> None:
        super().__init__(env, task_graph, rng_namespace="inverse_dynamics_mc")
        self.cfg = cfg
        self.sampler: PathDistractorSampler = cfg.sampler_cls(cfg.sampler_cfg)
        self._questions: list[InverseMCQuestion] = []

    def create_metrics(self) -> InverseDynamicsMCMetrics:
        return InverseDynamicsMCMetrics()

    def episode_info(self) -> dict:
        if not self._questions:
            return {}
        return {
            "correct_index": [q.correct_index for q in self._questions],
            "gt_path_name": [
                q.candidate_paths[q.correct_index].name for q in self._questions
            ],
            "num_choices": [len(q.candidate_paths) for q in self._questions],
            "valid": [q.valid for q in self._questions],
        }

    # -- Episode construction --

    def reset(self) -> list[InverseMCQuestion]:
        self.env.reset()
        n = self.num_envs
        D = self.cfg.sampler_cfg.num_distractors
        lo, hi = self.cfg.path_length_range

        # 1. Initial states; render #1.
        s_inits = [self.task_graph.sample_state(i, self._rngs[i]) for i in range(n)]
        initial_imgs = self._render_states(s_inits)

        # 2. GT rollout (n_slots=1 special case); render #2.
        lengths = [self._rngs[i].randint(lo, hi) for i in range(n)]
        gt_paths_l, gt_states_l, final_imgs, gt_counts = self._sample_and_rollout_with_retry(
            s_inits, lengths, self._sample_action_path, capture_img=True,
        )
        gt_paths = [pl[0] for pl in gt_paths_l]
        gt_states = [sl[0] for sl in gt_states_l]
        gt_valid = [c == 1 for c in gt_counts]

        # 3. Fill D distractor slots; reject collisions with GT end-state and
        #    duplicate edge-name tuples within each env. ``sample_fn`` closes
        #    over GT context so the retry loop's generic ``(env_idx, length)``
        #    sample signature stays shared with FD.
        # Seed ``seen`` with GT's key so a distractor cannot replicate GT's
        # edge-name sequence even if it lands at a different end-state.
        seen: list[set[tuple[str, ...]]] = [
            {tuple(e.name for e in gt_paths[i].edges)} for i in range(n)
        ]

        def accept(i: int, cand: ActionPath, end_state: StateNode) -> bool:
            key = tuple(e.name for e in cand.edges)
            if end_state == gt_states[i] or key in seen[i]:
                return False
            seen[i].add(key)
            return True

        def sample_fn(env_idx: int, length: int) -> ActionPath:
            return self.sampler.sample(
                self.task_graph, env_idx,
                s_init=s_inits[env_idx],
                gt_path=gt_paths[env_idx],
                gt_end_state=gt_states[env_idx],
                length=length,
                rng=self._rngs[env_idx],
            )

        distractor_paths, distractor_states, _, distractor_counts = self._sample_and_rollout_with_retry(
            s_inits, lengths, sample_fn,
            capture_img=False, n_slots=D, accept_fn=accept,
        )

        # 4. valid = GT rollout OK AND all D slots filled.
        valid = [gt_valid[i] and distractor_counts[i] == D for i in range(n)]
        self._questions = [
            self._build_question(
                i, initial_imgs[i], final_imgs[i],
                gt_paths[i], gt_states[i],
                distractor_paths[i], distractor_states[i],
                valid[i],
            )
            for i in range(n)
        ]
        return self._questions

    # -- Pipeline helpers --

    def _build_question(
        self,
        env_idx: int,
        initial_img: np.ndarray,
        final_img: np.ndarray,
        gt_path: ActionPath,
        gt_state: StateNode,
        distractor_paths: list[ActionPath | None],
        distractor_states: list[StateNode | None],
        valid: bool,
    ) -> InverseMCQuestion:
        """Shuffle ``[gt, *distractors]`` and assemble one question.

        For ``valid=False`` envs the distractor slots may be ``None``; the
        orchestrator masks these envs out before turn 0 so the agent never
        sees them, but we keep the candidate list shape stable (``1 + D``).
        """
        paths = [gt_path, *distractor_paths]
        states = [gt_state, *distractor_states]
        order = list(range(len(paths)))
        self._rngs[env_idx].shuffle(order)
        return InverseMCQuestion(
            initial_image=initial_img,
            final_image=final_img,
            candidate_paths=[paths[j] for j in order],  # type: ignore[misc]
            candidate_end_states=[states[j] for j in order],  # type: ignore[misc]
            correct_index=order.index(0),
            valid=valid,
        )
