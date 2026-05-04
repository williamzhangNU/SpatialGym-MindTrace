"""Dynamics primitives — graph-based state-transition abstractions.

Concept: state = node, action = edge. Each task ships a :class:`BaseTaskGraph`
subclass exposing its (state, action) graph; downstream wrappers (forward /
inverse / multi-step / etc.) query the same graph in different ways. Tasks
are not modified — the graph subclass reads/writes the env's state buffer
directly and lives in a sibling ``{task}_graph.py``.

Two ABCs live here:

* :class:`BaseTaskGraph` — per-task adapter (the graph view).
* :class:`BaseDynamicsEnv` — sim-layer wrapper contract (orchestrator-facing).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Hashable

import numpy as np

if TYPE_CHECKING:
    from ..metrics import BaseTaskMetrics


# Hashable + supports equality — frozen dataclass satisfies both.
StateNode = Hashable


@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action.

    Attributes:
        name: Human-readable label shown to the VLM (e.g. ``"turntable +2"``).
        tensor: Row matching the underlying ``env.cfg.action_space`` shape,
            fed verbatim to ``env.step``. Length is arbitrary, so multi-DOF
            action vectors (6-DOF, joint torques, etc.) are supported.
    """

    name: str
    tensor: tuple[float, ...]


@dataclass
class MCQuery:
    """Multiple-choice query payload (one per env per reset).

    Used by :class:`~spatial_gym.core.dynamics.forward_mc.ForwardDynamicsMCEnv`
    and any future MC variant (inverse, multi-step, ...).

    Attributes:
        initial_image: Pre-action scene image ``(H, W, 3)`` uint8.
        action: The action edge applied between initial and ground-truth states.
        candidate_images: ``1 + num_distractors`` images, post-shuffle order.
        candidate_states: State nodes parallel to ``candidate_images``.
        correct_index: Ground-truth index in the shuffled list.
    """

    initial_image: np.ndarray
    action: ActionEdge
    candidate_images: list[np.ndarray]
    candidate_states: list[StateNode]
    correct_index: int


# ---------------------------------------------------------------------------
# BaseTaskGraph — per-task (state, action) graph adapter
# ---------------------------------------------------------------------------


class BaseTaskGraph(ABC):
    """Abstract per-task ``(state, action)`` graph adapter.

    Each opt-in task ships a subclass in ``{task}_graph.py`` that reads/writes
    the env's internal state buffer. Subclasses must implement all five abstract
    methods. ``set_state`` and ``commit_to_sim`` are split so wrappers can render
    N envs with a single sim flush per candidate slot.
    """

    @abstractmethod
    def get_state(self, env_idx: int) -> StateNode:
        """Read this env's current state."""

    @abstractmethod
    def set_state(self, env_idx: int, s: StateNode) -> None:
        """Update env's state buffer at ``env_idx``. No sim write."""

    @abstractmethod
    def commit_to_sim(self, env_indices: Sequence[int]) -> None:
        """Flush buffered states for these envs to sim. Caller renders next."""

    @abstractmethod
    def edges(self) -> list[ActionEdge]:
        """Allowed action edges (excludes noop / done / multi-step terminators)."""

    @abstractmethod
    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode:
        """Sample a random valid state for ``env_idx`` (used for distractors)."""


# ---------------------------------------------------------------------------
# BaseDynamicsEnv — sim-layer wrapper contract
# ---------------------------------------------------------------------------


class BaseDynamicsEnv(ABC):
    """Sim-layer base for any dynamics-evaluation wrapper.

    Subclasses (FD-MC now; future inverse / free-form / multi-step) wrap a
    ``BaseSpatialEnv`` plus a :class:`BaseTaskGraph` and expose the
    orchestrator-facing surface declared below. ``reset`` is intentionally
    not abstract: subclasses return their own form-specific query type
    (``MCQuery`` for MC variants, free-form payloads for caption variants,
    etc.), so each subclass declares its own signature.
    """

    @property
    @abstractmethod
    def num_envs(self) -> int: ...

    @property
    @abstractmethod
    def task_name(self) -> str: ...

    @abstractmethod
    def create_metrics(self) -> "BaseTaskMetrics":
        """Factory: orchestrator calls this once at construction."""

    @abstractmethod
    def episode_info(self) -> dict:
        """Per-env privileged info from the last :py:meth:`reset`."""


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
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_next: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        """Return ``cfg.num_distractors`` distinct distractors, all ``≠ s, gt_next``."""
        raise NotImplementedError


class RandomDistractorSampler(DistractorSampler):
    """Default sampler: random states from ``task_graph.sample_state``, hash-deduped."""

    def sample(
        self,
        task_graph: BaseTaskGraph,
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
            cand = task_graph.sample_state(env_idx, rng)
            if cand in seen:
                continue
            seen.add(cand)
            distractors.append(cand)
        raise RuntimeError(
            f"RandomDistractorSampler: only {len(distractors)}/{self.cfg.num_distractors} "
            f"unique distractors after {self.cfg.max_resamples} attempts (env_idx={env_idx})."
        )
