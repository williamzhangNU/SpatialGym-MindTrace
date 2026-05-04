"""Forward Dynamics — graph-based state-transition evaluation wrapper.

Concept: state = node, action = edge. A task's :class:`DynamicsProvider`
exposes its (state, action) graph; :class:`ForwardDynamicsEnv` queries it to
build per-env multiple-choice questions ("which image shows the scene AFTER
this action?"). Task envs are not modified — the provider reads/writes the
env's state buffer directly and is defined in a sibling ``{task}_dynamics.py``.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Hashable, Protocol, runtime_checkable

import numpy as np
import torch

from .metrics import BaseTaskMetrics, RunMetrics
from .utils.seed import derive_seed

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv


# Hashable + supports equality. ``frozen dataclass`` satisfies both.
StateNode = Hashable


@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action.

    Attributes:
        name: Human-readable label shown to the VLM (e.g. ``"turntable 2"``).
        tensor: Row matching the underlying ``env.cfg.action_space`` shape,
            fed verbatim to ``env.step``.
    """

    name: str
    tensor: tuple[float, ...]


@dataclass
class FDQuery:
    """Forward-dynamics multiple-choice query for a single env.

    Attributes:
        initial_image: RGB image of the scene before the action (H, W, 3) uint8.
        action: The action edge applied between initial and ground-truth states.
        candidate_images: ``1 + num_distractors`` images, post-shuffle order.
        candidate_states: State nodes parallel to ``candidate_images``.
        correct_index: Index of the ground-truth image in the shuffled list.
    """

    initial_image: np.ndarray
    action: ActionEdge
    candidate_images: list[np.ndarray]
    candidate_states: list[StateNode]
    correct_index: int


@runtime_checkable
class DynamicsProvider(Protocol):
    """Per-task dynamics capability. Defined in ``{task}_dynamics.py``.

    Reads/writes the underlying env's internal state buffers. State writes
    are split into a buffer-update (:py:meth:`set_state`) and a sim-flush
    (:py:meth:`commit_to_sim`) so the wrapper can render N envs with one
    pass per candidate slot instead of N passes.
    """

    def get_state(self, env_idx: int) -> StateNode: ...

    def set_state(self, env_idx: int, s: StateNode) -> None:
        """Update env's state buffer at ``env_idx``. No sim write."""

    def commit_to_sim(self, env_indices: Sequence[int]) -> None:
        """Flush buffered states for these envs to sim. Caller renders next."""

    def edges(self) -> list[ActionEdge]:
        """Allowed action edges (excludes noop / done / multi-step terminators)."""

    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode:
        """Sample a random valid state for ``env_idx`` (used for distractors)."""


# ---------------------------------------------------------------------------
# Distractor sampling
# ---------------------------------------------------------------------------


@dataclass
class DistractorSamplerCfg:
    """Config for distractor sampling."""

    num_distractors: int = 3
    max_resamples: int = 20


class DistractorSampler:
    """Base distractor sampler — override :py:meth:`sample` for hard-negative strategies."""

    def __init__(self, cfg: DistractorSamplerCfg) -> None:
        self.cfg = cfg

    def sample(
        self,
        provider: DynamicsProvider,
        env_idx: int,
        s: StateNode,
        gt_next: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        """Return ``cfg.num_distractors`` distinct distractors, all ``≠ s, gt_next``."""
        raise NotImplementedError


class RandomDistractorSampler(DistractorSampler):
    """Default sampler: random states from ``provider.sample_state``, hash-deduped."""

    def sample(
        self,
        provider: DynamicsProvider,
        env_idx: int,
        s: StateNode,
        gt_next: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        distractors: list[StateNode] = []
        seen: set[StateNode] = {s, gt_next}
        for _ in range(self.cfg.max_resamples):
            if len(distractors) == self.cfg.num_distractors:
                return distractors
            cand = provider.sample_state(env_idx, rng)
            if cand in seen:
                continue
            seen.add(cand)
            distractors.append(cand)
        raise RuntimeError(
            f"RandomDistractorSampler: only {len(distractors)}/{self.cfg.num_distractors} "
            f"unique distractors after {self.cfg.max_resamples} attempts (env_idx={env_idx})."
        )


# ---------------------------------------------------------------------------
# ForwardDynamicsEnv
# ---------------------------------------------------------------------------


@dataclass
class ForwardDynamicsCfg:
    """Wrapper config — independent of EnvCfg / VLMEnvCfg / AgentCfg."""

    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[DistractorSampler] = RandomDistractorSampler

    def task_settings(self) -> dict:
        """Returned to the orchestrator for run-metadata logging."""
        return {
            "num_distractors": self.sampler_cfg.num_distractors,
            "max_resamples": self.sampler_cfg.max_resamples,
            "sampler_cls": self.sampler_cls.__name__,
        }


class ForwardDynamicsMetrics(BaseTaskMetrics):
    """FD metrics: success-rate (inherited) plus per-action accuracy."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        run = super().compute(trajectories, task_settings, episode_info)

        # Per-action breakdown: action_name -> (n_correct, n_total)
        action_names = (episode_info or {}).get("action_name", []) if episode_info else []
        per_action: dict[str, list[int]] = {}
        per_env_rows: list[dict] = []
        for i, traj in enumerate(trajectories):
            if not traj:
                continue
            success = bool(traj[-1].get("success", False))
            name = action_names[i] if i < len(action_names) else "unknown"
            counts = per_action.setdefault(name, [0, 0])
            counts[0] += int(success)
            counts[1] += 1
            per_env_rows.append({
                "env_idx": i,
                "action": name,
                "success": success,
                "raw_text": traj[-1].get("raw_text", ""),
                "parsed_action": traj[-1].get("parsed_action", ""),
            })

        run.per_env = per_env_rows
        for name, (correct, total) in per_action.items():
            run.scalars[f"acc_{name}"] = correct / total if total else 0.0
        return run


class ForwardDynamicsEnv:
    """Tensor/sim-level FD wrapper. Produces one :class:`FDQuery` per env per :py:meth:`reset`.

    Composition (not inheritance): wraps a :class:`BaseSpatialEnv` and a
    :class:`DynamicsProvider`. Proxies ``create_metrics / episode_info /
    cfg.task_settings / task_name`` so :class:`MultiTurnOrchestrator` works
    unchanged when it accesses ``vlm_env.env.X``.

    Render strategy is batched per candidate slot: 1 (initial) + 1 (post-action
    via ``env.step``) + ``num_distractors`` (one per distractor slot) total
    render passes.
    """

    def __init__(
        self,
        env: BaseSpatialEnv,
        provider: DynamicsProvider,
        cfg: ForwardDynamicsCfg,
    ) -> None:
        self.env = env
        self.provider = provider
        self.cfg = cfg
        self.sampler: DistractorSampler = cfg.sampler_cls(cfg.sampler_cfg)

        # Top-level RNG seeded from env config; per-env streams keyed by env_idx.
        seed = derive_seed(env.cfg.seed, "forward_dynamics")
        self._rng = random.Random(seed)

        # Per-episode state, populated by reset().
        self._queries: list[FDQuery] = []

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        spec = getattr(self.env, "spec", None)
        if spec is not None and spec.id:
            return spec.id
        return self.env.__class__.__name__

    def create_metrics(self) -> ForwardDynamicsMetrics:
        """Factory for orchestrator: FD-flavored metrics."""
        return ForwardDynamicsMetrics()

    def episode_info(self) -> dict:
        """Per-env privileged info from the last :py:meth:`reset`."""
        if not self._queries:
            return {}
        return {
            "correct_index": [q.correct_index for q in self._queries],
            "action_name": [q.action.name for q in self._queries],
            "num_choices": [len(q.candidate_images) for q in self._queries],
        }

    def reset(self) -> list[FDQuery]:
        """Produce one FDQuery per env and return them.

        Steps:
            1. ``env.reset()`` — clean underlying state.
            2. Sample per-env ``s_init`` and one ``ActionEdge`` per env.
            3. Render initial image (1 pass).
            4. ``env.step(action_tensor)`` to get GT next state + image (1 pass).
            5. Sample ``K`` distractor states per env.
            6. Render each distractor slot (K passes).
            7. Per env: shuffle ``[gt, *distractors]`` and assemble FDQuery.
        """
        self.env.reset()
        n = self.num_envs
        env_indices = list(range(n))
        edges = self.provider.edges()
        if not edges:
            raise RuntimeError("DynamicsProvider.edges() returned empty list.")

        # 1. Sample per-env initial states and actions.
        s_inits: list[StateNode] = [
            self.provider.sample_state(i, self._rng) for i in env_indices
        ]
        actions: list[ActionEdge] = [self._rng.choice(edges) for _ in env_indices]

        # 2. Render initial scene.
        for i in env_indices:
            self.provider.set_state(i, s_inits[i])
        self.provider.commit_to_sim(env_indices)
        self.env._sync_and_render()
        initial_imgs = self._capture_images()  # (N, H, W, 3) np.uint8

        # 3. Apply each env's chosen action through the underlying env.
        action_tensor = torch.tensor(
            [list(a.tensor) for a in actions],
            device=self.env.device, dtype=torch.float32,
        )
        self.env.step(action_tensor)
        gt_states: list[StateNode] = [self.provider.get_state(i) for i in env_indices]
        gt_imgs = self._capture_images()  # (N, H, W, 3)

        # 4. Sample distractors per env.
        K = self.cfg.sampler_cfg.num_distractors
        distractors: list[list[StateNode]] = [
            self.sampler.sample(self.provider, i, s_inits[i], gt_states[i], self._rng)
            for i in env_indices
        ]

        # 5. Batched render: one pass per distractor slot.
        distractor_imgs: list[np.ndarray] = []  # K arrays of shape (N, H, W, 3)
        for k in range(K):
            for i in env_indices:
                self.provider.set_state(i, distractors[i][k])
            self.provider.commit_to_sim(env_indices)
            self.env._sync_and_render()
            distractor_imgs.append(self._capture_images())

        # 6. Per env: shuffle [gt, *distractors] and build FDQuery.
        queries: list[FDQuery] = []
        for i in env_indices:
            states = [gt_states[i]] + distractors[i]                      # idx 0 = GT
            imgs = [gt_imgs[i]] + [distractor_imgs[k][i] for k in range(K)]
            order = list(range(K + 1))
            self._rng.shuffle(order)
            shuffled_states = [states[j] for j in order]
            shuffled_imgs = [imgs[j] for j in order]
            correct_idx = order.index(0)
            queries.append(FDQuery(
                initial_image=initial_imgs[i],
                action=actions[i],
                candidate_images=shuffled_imgs,
                candidate_states=shuffled_states,
                correct_index=correct_idx,
            ))

        self._queries = queries
        return queries

    def _capture_images(self) -> np.ndarray:
        """Read scene camera RGB as ``(N, H, W, 3)`` numpy uint8."""
        rgb = self.env.scene["camera"].data.output["rgb"][..., :3]
        if rgb.is_floating_point():
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8)
        return rgb.cpu().numpy()
