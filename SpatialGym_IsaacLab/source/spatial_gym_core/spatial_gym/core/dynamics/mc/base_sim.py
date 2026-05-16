"""Shared sim-layer scaffold for MC dynamics envs (FD-MC, ID-MC).

Owns the rollout / render / retry primitives; subclasses implement ``reset()``
with form-specific logic on top.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from ...utils.image import to_uint8_rgb
from ...utils.rng import make_per_env_python_rngs
from ..base import ActionPath, BaseDynamicsEnv, BaseTaskGraph, StateNode

if TYPE_CHECKING:
    from ...base_env import BaseSpatialEnv


class BaseDynamicsMCEnv(BaseDynamicsEnv):
    """Shared sim primitives for MC dynamics envs (FD-MC, ID-MC).

    Subclass contract: implement ``reset()`` composing the helpers here, plus
    ``create_metrics()`` and ``episode_info()`` from :class:`BaseDynamicsEnv`.
    """

    #: Per-env extra rollout rounds beyond the first ``n_slots`` attempts.
    MAX_RESAMPLES: int = 20

    def __init__(
        self,
        env: BaseSpatialEnv,
        task_graph: BaseTaskGraph,
        rng_namespace: str,
    ) -> None:
        self.env = env
        self.task_graph = task_graph
        # Variation-id-seeded per-env RNGs for K×B replay determinism.
        self._rngs: list[random.Random] = make_per_env_python_rngs(env, rng_namespace)

    # -- Render primitives --

    def _render_states(self, states: list[StateNode]) -> np.ndarray:
        """Set per-env states, flush once, render once, capture batched RGB."""
        self.task_graph.set_states(states)
        self.task_graph.commit_states()
        self.env._sync_and_render()
        return self._capture_images()

    def _capture_images(self) -> np.ndarray:
        """Read camera RGB ``(N, H, W, 3) uint8``. Must follow a render."""
        rgb = self.env.scene["camera"].data.output["rgb"][..., :3]
        return to_uint8_rgb(rgb).cpu().numpy()

    # -- Rollout primitives --

    def _sample_action_path(self, env_idx: int, length: int) -> ActionPath:
        """``length`` random edges from ``task_graph.sample_action`` (the default GT/distractor sampler)."""
        edges = tuple(
            self.task_graph.sample_action(env_idx, self._rngs[env_idx])
            for _ in range(length)
        )
        return ActionPath(edges=edges)

    def _batched_rollout(
        self,
        s_inits: list[StateNode],
        paths: list[ActionPath | None],
        *,
        capture_img: bool,
    ) -> tuple[list[StateNode], np.ndarray | None, list[bool]]:
        """Reset each env to ``s_inits`` then walk per-env ``paths`` in one batched ``env.step`` loop.

        Args:
            s_inits: Per-env initial states (length ``n = num_envs``).
            paths: Per-env path to execute. ``None``, "past length" and
                "already invalid this round" slots are filled with ``noop_row``
                so the batched step keeps tensor shape but no-ops that env.
            capture_img: If True, captures the camera batch once at the end.

        Returns:
            end_states: Per-env state after the rollout (``task_graph.get_states``).
            imgs: ``(n, H, W, 3)`` uint8 batch if ``capture_img=True`` else ``None``.
            valid: Per-env flag — True iff the env never hit ``action_failed``
                / terminated / truncated mid-rollout.
        """
        # Reset every env to s_inits.
        self.task_graph.set_states(s_inits)
        self.task_graph.commit_states()

        device = self.env.device
        n = self.num_envs
        action_dim: int = self.env.cfg.action_space
        # NOOP convention: every task reserves tensor index 0 for NOOP
        # (enforced by BaseMultiTurnVLMEnv), so ``[0.0] * action_dim`` decodes
        # to NOOP regardless of any extras columns appended after column 0.
        noop_row = [0.0] * action_dim

        lengths = [len(p.edges) if p is not None else 0 for p in paths]
        lengths_t = torch.tensor(lengths, device=device, dtype=torch.long)
        max_len = int(lengths_t.max().item()) if n > 0 else 0
        ever_invalid = torch.zeros(n, dtype=torch.bool, device=device)

        # No steps anywhere → just sync state, optionally capture, return.
        if max_len == 0:
            self.env._sync_and_render()
            return (
                self.task_graph.get_states(),
                self._capture_images() if capture_img else None,
                [True] * n,
            )

        for step_idx in range(max_len):
            active = (~ever_invalid) & (step_idx < lengths_t)
            action_rows: list[list[float]] = []
            for i, is_active in enumerate(active.tolist()):
                if is_active and paths[i] is not None and step_idx < len(paths[i].edges):
                    action_rows.append(list(paths[i].edges[step_idx].tensor))
                else:
                    action_rows.append(noop_row)
            action_tensor = torch.tensor(action_rows, device=device, dtype=torch.float32)
            _, _, terminated, truncated, info = self.env.step(action_tensor)
            action_failed = info.get("action_failed", torch.zeros_like(terminated))
            ever_invalid |= action_failed | (active & (terminated | truncated))

        return (
            self.task_graph.get_states(),
            self._capture_images() if capture_img else None,
            (~ever_invalid).tolist(),
        )

    def _sample_and_rollout_with_retry(
        self,
        s_inits: list[StateNode],
        lengths: list[int],
        sample_fn: Callable[[int, int], ActionPath],
        *,
        capture_img: bool,
        n_slots: int = 1,
        accept_fn: Callable[[int, ActionPath, StateNode], bool] | None = None,
    ) -> tuple[
        list[list[ActionPath | None]],
        list[list[StateNode | None]],
        np.ndarray | None,
        list[int],
    ]:
        """Per env, sample + rollout in batched rounds until each env collects ``n_slots`` accepted attempts or budget runs out.

        ``n_slots=1`` is the single-path retry case (FD/ID GT). ``n_slots>1`` is
        the multi-slot accumulator (ID distractor fill); callers supply
        ``accept_fn`` to gate beyond rollout-valid (e.g. collision check + dedup).

        Args:
            s_inits: Per-env initial states (length ``n = num_envs``).
            lengths: Per-env path length.
            sample_fn: ``(env_idx, length) → ActionPath``, called once per
                still-pending env per round.
            capture_img: If True, captures the camera batch on each round the
                env was still pending (per-env latest image).
            n_slots: Target accepted samples per env.
            accept_fn: ``(env_idx, cand, end_state) → bool`` filter applied on
                top of rollout-validity. Default: accept any rollout-valid
                attempt. Implementations own any per-env dedup state.

        Returns:
            paths: ``n × n_slots`` ``ActionPath | None``. Each slot holds the
                most recent attempt written to it — accepted for filled slots;
                last attempt for the current pending slot in invalid envs.
                Gate on ``counts`` (not ``None``-ness) to tell filled apart.
            states: Parallel ``n × n_slots`` ``StateNode | None``.
            imgs: ``(n, H, W, 3)`` uint8 if ``capture_img=True`` else ``None``.
            counts: Per-env number of accepted slots (``≤ n_slots``).
        """
        n = self.num_envs
        paths: list[list[ActionPath | None]] = [[None] * n_slots for _ in range(n)]
        states: list[list[StateNode | None]] = [[None] * n_slots for _ in range(n)]
        imgs: np.ndarray | None = None
        pending: list[int] = [n_slots] * n

        for _ in range(n_slots + self.MAX_RESAMPLES):
            if not any(pending):
                break
            cand_paths: list[ActionPath | None] = [
                sample_fn(i, lengths[i]) if pending[i] else None
                for i in range(n)
            ]
            cand_end_states, cand_imgs, rollout_valid = self._batched_rollout(
                s_inits, cand_paths, capture_img=capture_img,
            )
            pending_idx = [i for i, p in enumerate(pending) if p > 0]
            for i in pending_idx:
                cand = cand_paths[i]
                slot = n_slots - pending[i]
                paths[i][slot] = cand
                states[i][slot] = cand_end_states[i]
                if cand is not None and rollout_valid[i] and (
                    accept_fn is None or accept_fn(i, cand, cand_end_states[i])
                ):
                    pending[i] -= 1
            if capture_img and cand_imgs is not None:
                if imgs is None:
                    imgs = cand_imgs.copy()
                else:
                    imgs[pending_idx] = cand_imgs[pending_idx]

        counts = [n_slots - p for p in pending]
        return paths, states, imgs, counts
