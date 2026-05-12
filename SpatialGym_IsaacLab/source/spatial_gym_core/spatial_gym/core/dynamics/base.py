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
from dataclasses import dataclass, fields
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

import torch

from ..utils.env_meta import resolve_task_name


def _infer_dtype(sample: Any) -> torch.dtype:
    """Default dtype for a Python scalar/tuple — bool/int/float and tuples thereof."""
    if isinstance(sample, bool):
        return torch.bool
    if isinstance(sample, int):
        return torch.long
    if isinstance(sample, float):
        return torch.float32
    if isinstance(sample, tuple) and sample:
        return _infer_dtype(sample[0])
    raise TypeError(f"Cannot infer tensor dtype from {type(sample).__name__}")

if TYPE_CHECKING:
    from ..base_env import BaseSpatialEnv
    from ..metrics import BaseTaskMetrics
    from ..vlm_env import BaseMultiTurnVLMEnv


class StateNode(ABC):
    """Abstract base for per-env state nodes.

    Subclass convention:
        * Use ``@dataclass(frozen=True)`` — gives free ``__hash__`` / ``__eq__``,
          satisfying the "node in a (state, action) graph" role for dynamics.
        * Inherit :meth:`to_tensors` / :meth:`from_tensors` defaults; both
          reflect over ``@dataclass`` fields with dtype inference, so simple
          subclasses (scalar / numeric-tuple fields) need zero override.
        * Override one or both when fields need custom handling (e.g. ``None``
          slots, per-state post-processing like MR's hemisphere canonicalization
          or hash-stable rounding).

    Convention: both methods key on ``@dataclass`` field names. The env's
    ``set_states`` / ``get_states`` build a ``{field_name: tensor}`` view of
    their batched buffers and pass it through.
    """

    @classmethod
    def to_tensors(
        cls, states: Sequence[StateNode], device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Batch ``list[StateNode] → {field_name: Tensor}``.

        Default: one tensor per dataclass field, dtype inferred from the first
        value via :func:`_infer_dtype` (``int → long``, ``float / tuple[float] →
        float32``, ``bool → bool``). Override when default inference fails.
        """
        out: dict[str, torch.Tensor] = {}
        if not states:
            return out
        for f in fields(cls):  # type: ignore[arg-type]
            values = [getattr(s, f.name) for s in states]
            out[f.name] = torch.tensor(values, device=device, dtype=_infer_dtype(values[0]))
        return out

    @classmethod
    def from_tensors(
        cls, buffers: Mapping[str, torch.Tensor], ids: torch.Tensor,
    ) -> list[StateNode]:
        """Read per-env nodes from a ``{field_name: tensor}`` view of env buffers.

        Default: index each field's tensor by ``ids``; scalar fields → ``.item()``,
        rank ≥ 1 fields → ``tuple(.tolist())``. Override for per-state
        post-processing (e.g. canonicalization, rounding for hash stability).
        """
        if len(ids) == 0:
            return []
        out: list[StateNode] = []
        for i in ids.tolist():
            kwargs: dict[str, Any] = {}
            for f in fields(cls):  # type: ignore[arg-type]
                val = buffers[f.name][i]
                kwargs[f.name] = val.item() if val.dim() == 0 else tuple(val.tolist())
            out.append(cls(**kwargs))
        return out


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
    """Per-task ``(state, action)`` graph topology.

    Subclasses provide ``sample_state`` and (optionally) ``sample_action``;
    live state I/O is forwarded to the underlying ``BaseSpatialEnv`` so callers
    can drive the graph directly without juggling env vs. graph references.

    Subclass contract:
        action_help (str): human-readable glossary for the action vocabulary.
            Shared between the FD-MC system prompt and the task's VLM prompt.
        sample_action: random :class:`ActionEdge` per call. Default delegates
            to ``vlm_env.sample_random_action_with_tensor`` (single source of
            truth with the random-agent baseline). Override if the sampler can
            return terminators or is state-dependent.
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

    # -- State I/O forwarders --

    def get_states(
        self, env_ids: Sequence[int] | None = None,
    ) -> list[StateNode]:
        """Read per-env current states from the underlying env."""
        return self.env.get_states(env_ids)

    def set_states(
        self,
        states: Sequence[StateNode],
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write states to the env's internal buffers (no sim flush)."""
        self.env.set_states(states, env_ids)

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Flush buffered states from the env to the simulator."""
        self.env.commit_states(env_ids)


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
