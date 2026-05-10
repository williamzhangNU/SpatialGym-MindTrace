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

MC-specific payload + samplers live in the sibling :mod:`.mc` subpackage —
non-MC forms (e.g. free-form generation) won't depend on it.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Hashable
from typing import TYPE_CHECKING

from ..utils.env_meta import resolve_task_name

if TYPE_CHECKING:
    from ..base_env import BaseSpatialEnv
    from ..metrics import BaseTaskMetrics
    from ..vlm_env import BaseMultiTurnVLMEnv


# Hashable + supports equality — frozen dataclass satisfies both.
StateNode = Hashable


@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action — one edge in the (state, action) graph.

    Attributes:
        name: Human-readable label shown to the VLM (e.g. ``"yaw +2"``).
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


# ---------------------------------------------------------------------------
# BaseTaskGraph — per-task (state, action) graph adapter
# ---------------------------------------------------------------------------


class BaseTaskGraph(ABC):
    """Per-task ``(state, action)`` graph topology — ``sample_action`` + ``sample_state``.

    Pure topology: live state I/O is on env (``get_states`` / ``set_states`` /
    ``commit_states``); multi-step paths are walked on the real env.

    Subclass contract:
        action_help (str): optional human-readable glossary explaining the
            action vocabulary (e.g. what each ``ActionEdge.name`` means). Shared
            between the FD-MC system prompt and the task's own VLM prompt so
            descriptions live in one place.
        sample_action: random :class:`ActionEdge` per call. Default delegates
            to ``vlm_env.sample_random_action_with_tensor`` (text sampler +
            shared ``_parse_to_row``) — single source of truth with the
            random-agent baseline. Override only if the sampler can return
            terminators or is state-dependent.
        sample_state: random valid state per env (used for distractor sampling).
    """

    action_help: str = ""

    def __init__(self, env: BaseSpatialEnv) -> None:
        self.env = env
        self.vlm_env: BaseMultiTurnVLMEnv = env.create_vlm_env()  # type: ignore[assignment]

    def sample_action(self, env_idx: int, rng: random.Random) -> ActionEdge:
        """Default: delegate to ``vlm_env.sample_random_action_with_tensor``.

        Override if the VLM sampler returns terminators or depends on env
        state in ways FD's pre-sampling pattern can't tolerate.
        """
        sampled = self.vlm_env.sample_random_action_with_tensor(env_idx, rng)
        return ActionEdge(name=sampled.text, tensor=sampled.tensor)

    @abstractmethod
    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode:
        """Sample a random valid state for ``env_idx`` (used for distractors)."""


# ---------------------------------------------------------------------------
# BaseDynamicsEnv — sim-layer wrapper contract
# ---------------------------------------------------------------------------


class BaseDynamicsEnv(ABC):
    """Sim-layer base for dynamics wrappers — ``reset()`` is not abstract since subclasses return form-specific query types.

    ``num_envs`` / ``task_name`` proxy to ``self.env`` by default; subclasses
    only need to set ``self.env`` in ``__init__`` and implement the two
    abstracts (``create_metrics`` / ``episode_info``).
    """

    env: BaseSpatialEnv

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        return resolve_task_name(self.env)

    @abstractmethod
    def create_metrics(self) -> BaseTaskMetrics:
        """Factory: orchestrator calls this once at construction."""

    @abstractmethod
    def episode_info(self) -> dict:
        """Per-env privileged info from the last :py:meth:`reset`."""
