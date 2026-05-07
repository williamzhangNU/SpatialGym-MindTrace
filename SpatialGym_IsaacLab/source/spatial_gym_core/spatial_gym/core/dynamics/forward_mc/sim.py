"""Sim-layer FD-MC env — wraps a ``BaseSpatialEnv`` + ``BaseTaskGraph``."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch

from ...utils.env_meta import resolve_task_name
from ...utils.image import to_uint8_rgb
from ...utils.rng import make_per_env_python_rngs
from ..base import (
    ActionEdge,
    ActionPath,
    BaseDynamicsEnv,
    BaseTaskGraph,
    DistractorSampler,
    MCQuestion,
    StateNode,
)
from .cfg import ForwardDynamicsMCCfg
from .metrics import ForwardDynamicsMCMetrics

if TYPE_CHECKING:
    from ...base_env import BaseSpatialEnv


class ForwardDynamicsMCEnv(BaseDynamicsEnv):
    """Sim-layer FD-MC wrapper — composes a ``BaseSpatialEnv`` + ``BaseTaskGraph``; ``reset() → list[MCQuestion]``."""

    def __init__(
        self,
        env: BaseSpatialEnv,
        task_graph: BaseTaskGraph,
        cfg: ForwardDynamicsMCCfg,
    ) -> None:
        self.env = env
        self.task_graph = task_graph
        self.cfg = cfg
        self.sampler: DistractorSampler = cfg.sampler_cls(cfg.sampler_cfg)
        # Keyed by variation_id so the B repeats of one variation share a seed (K×B replay).
        self._rngs: list[random.Random] = make_per_env_python_rngs(env, "forward_dynamics_mc")
        self._questions: list[MCQuestion] = []

    # -- Orchestrator-facing proxies (vlm_env.env.X calls reach here) --

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        return resolve_task_name(self.env)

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

    def reset(self) -> list[MCQuestion]:
        """Build one MCQuestion per env. ``D + 2`` render passes regardless of path length (multi-step ``env.step`` captures only at the end)."""
        self.env.reset()
        s_inits = [self.task_graph.sample_state(i, self._rngs[i]) for i in range(self.num_envs)]
        initial_imgs = self._render_states(s_inits)
        paths, gt_states, gt_imgs, valid = self._rollout_random_paths()
        distractors = self._sample_distractors(s_inits, gt_states)
        distractor_imgs = self._render_distractor_slots(distractors)

        self._questions = [
            self._build_question(
                i, initial_imgs[i], paths[i], gt_states[i],
                gt_imgs[i], distractors[i], distractor_imgs, valid[i],
            )
            for i in range(self.num_envs)
        ]
        return self._questions

    # -- Pipeline helpers --

    def _render_states(self, states: list[StateNode]) -> np.ndarray:
        """Set per-env states, flush once, render once, capture batched RGB."""
        self.env.set_states(states)
        self.env.commit_states()
        self.env._sync_and_render()
        return self._capture_images()

    def _rollout_random_paths(
        self,
    ) -> tuple[list[ActionPath], list[StateNode], np.ndarray, list[bool]]:
        """Sample + step a random ``ActionPath`` per env on the real env. ``valid=False`` if any active step set ``info["action_failed"]`` or hit terminated/truncated mid-path."""
        candidate_edges = self.task_graph.edges
        assert candidate_edges, "BaseTaskGraph.edges is empty."

        device = self.env.device
        n = self.num_envs
        lo, hi = self.cfg.path_length_range

        # Pre-draw per env so each RNG advances exactly ``1 + length_i`` times.
        lengths = [self._rngs[i].randint(lo, hi) for i in range(n)]
        edge_seqs: list[list[int]] = [
            [self._rngs[i].randrange(len(candidate_edges)) for _ in range(lengths[i])]
            for i in range(n)
        ]
        lengths_t = torch.tensor(lengths, device=device, dtype=torch.long)
        max_len = int(lengths_t.max().item())
        action_dim = len(candidate_edges[0].tensor)
        edge_table = torch.tensor(
            [list(e.tensor) for e in candidate_edges], device=device, dtype=torch.float32,
        )  # (E, action_dim)

        chosen_edges: list[list[ActionEdge]] = [[] for _ in range(n)]
        ever_invalid = torch.zeros(n, dtype=torch.bool, device=device)

        for step_idx in range(max_len):
            active = (~ever_invalid) & (step_idx < lengths_t)
            edge_idx = torch.tensor(
                [edge_seqs[i][step_idx] if step_idx < lengths[i] else 0 for i in range(n)],
                device=device, dtype=torch.long,
            )
            action_tensor = torch.zeros(n, action_dim, device=device)
            action_tensor[active] = edge_table[edge_idx[active]]

            for i, do_step in enumerate(active.tolist()):
                if do_step:
                    chosen_edges[i].append(candidate_edges[edge_seqs[i][step_idx]])

            _, _, terminated, truncated, info = self.env.step(action_tensor)
            action_failed = info.get("action_failed", torch.zeros_like(terminated))
            # Only count terminated/truncated against active envs
            ever_invalid |= action_failed | (active & (terminated | truncated))

        valid = (~ever_invalid).tolist()
        paths = [ActionPath(edges=tuple(c)) for c in chosen_edges]
        return paths, self.env.get_states(), self._capture_images(), valid

    def _sample_distractors(
        self, s_inits: list[StateNode], gt_states: list[StateNode],
    ) -> list[list[StateNode]]:
        """Per env, sample ``D`` distractors distinct from ``s_init`` and ``gt``."""
        return [
            self.sampler.sample(self.task_graph, i, s_inits[i], gt_states[i], self._rngs[i])
            for i in range(self.num_envs)
        ]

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
    ) -> MCQuestion:
        """Shuffle ``[gt, *distractors]`` and assemble one question (GT pre-shuffle at idx 0)."""
        states = [gt_state, *distractors]
        imgs = [gt_img, *(d_imgs[env_idx] for d_imgs in distractor_imgs)]
        order = list(range(len(states)))
        self._rngs[env_idx].shuffle(order)
        return MCQuestion(
            initial_image=initial_img,
            action=action,
            candidate_images=[imgs[j] for j in order],
            candidate_states=[states[j] for j in order],
            correct_index=order.index(0),
            valid=valid,
        )

    def _capture_images(self) -> np.ndarray:
        """Read camera RGB ``(N, H, W, 3) uint8``. Must follow a render — buffer is overwritten on next step."""
        rgb = self.env.scene["camera"].data.output["rgb"][..., :3]
        return to_uint8_rgb(rgb).cpu().numpy()
