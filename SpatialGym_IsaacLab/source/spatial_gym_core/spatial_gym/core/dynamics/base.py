"""Dynamics primitives — graph-based state-transition abstractions.

Concept: state = node, action = edge. Each opt-in task ships a
:class:`BaseTaskGraph` subclass declaring its (state, action) graph topology;
downstream wrappers (forward / inverse / multi-step / etc.) query the same
graph in different ways. Live sim state I/O is owned by the env itself via
:meth:`BaseSpatialEnv.get_states / set_states / commit_states` — the graph is
pure topology.

Two ABCs live here:

* :class:`BaseTaskGraph` — per-task topology adapter (edges + sampling).
* :class:`BaseDynamicsEnv` — sim-layer wrapper contract (orchestrator-facing).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Hashable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..metrics import BaseTaskMetrics


# Hashable + supports equality — frozen dataclass satisfies both.
StateNode = Hashable


@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action — one edge in the (state, action) graph.

    Attributes:
        name: Human-readable label shown to the VLM (e.g. ``"turntable +2"``).
        tensor: Row matching the underlying ``env.cfg.action_space`` shape,
            fed verbatim to ``env.step``. Length is arbitrary, so multi-DOF
            action vectors (6-DOF, joint torques, etc.) are supported.
    """

    name: str
    tensor: tuple[float, ...]


@dataclass(frozen=True)
class ActionPath:
    """Sequence of :class:`ActionEdge` (one per ``env.step``); length 1 is a single-step path."""

    edges: tuple[ActionEdge, ...]

    @property
    def name(self) -> str:
        """Human-readable label — joins child edge names with ``→``."""
        return " → ".join(e.name for e in self.edges)

    def __len__(self) -> int:
        return len(self.edges)


@dataclass
class MCQuestion:
    """Multiple-choice question payload (one per env per reset).

    Attributes:
        initial_image: Pre-action scene image ``(H, W, 3)`` uint8.
        action: The action path applied between initial and ground-truth states
            (length 1 for single-step episodes, > 1 for multi-step).
        candidate_images: ``1 + num_distractors`` images, post-shuffle order.
        candidate_states: State nodes parallel to ``candidate_images``.
        correct_index: Ground-truth index in the shuffled list.
        valid: ``False`` if the env terminated mid-path while walking the GT
            sequence — metrics drop these envs entirely. Default ``True``.
    """

    initial_image: np.ndarray
    action: ActionPath
    candidate_images: list[np.ndarray]
    candidate_states: list[StateNode]
    correct_index: int
    valid: bool = True


# ---------------------------------------------------------------------------
# BaseTaskGraph — per-task (state, action) graph adapter
# ---------------------------------------------------------------------------


class BaseTaskGraph(ABC):
    """Per-task ``(state, action)`` graph topology — ``edges`` attribute + ``sample_state``.

    Pure topology: live state I/O is on env (``get_states`` / ``set_states`` /
    ``commit_states``); multi-step paths are walked on the real env.

    Subclass contract:
        edges (list[ActionEdge]): task's static action set, assigned in ``__init__``.
            Excludes noop / done / multi-step terminators.
        action_help (str): optional human-readable glossary explaining the
            action vocabulary (e.g. what each ``ActionEdge.name`` means). Shared
            between the FD-MC system prompt and the task's own VLM prompt so
            descriptions live in one place.
        sample_state: random valid state per env (used for distractor sampling).
    """

    edges: list[ActionEdge]
    action_help: str = ""

    @abstractmethod
    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode:
        """Sample a random valid state for ``env_idx`` (used for distractors)."""


# ---------------------------------------------------------------------------
# BaseDynamicsEnv — sim-layer wrapper contract
# ---------------------------------------------------------------------------


class BaseDynamicsEnv(ABC):
    """Sim-layer base for dynamics wrappers — ``reset()`` is not abstract since subclasses return form-specific query types."""

    @property
    @abstractmethod
    def num_envs(self) -> int: ...

    @property
    @abstractmethod
    def task_name(self) -> str: ...

    @abstractmethod
    def create_metrics(self) -> BaseTaskMetrics:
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
