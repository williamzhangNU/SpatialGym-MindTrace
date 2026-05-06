"""Shared primitives for the Mental Rotation task."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from spatial_gym.core import make_act_idx

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)
CAMERA_EYE = (-3.0, 0.0, 0.5)

# Agent-facing actions. Direction sign folds into the text-parsed signed
# multiplier (e.g. ``turntable 3`` → mult=+3; ``turntable -1`` → mult=-1).
ACTIONS: tuple[str, ...] = ("turntable", "tilt", "roll", "done")
# Action name → tensor index (matches BaseMultiTurnVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: (action_name, optional signed multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*(-?\d+))?",
    re.IGNORECASE,
)

# Shared action glossary — reused by the task env's system prompt and by the
# FD-MC task graph (via ``MentalRotationGraph.action_help``). Single source of
# truth for what each rotation action means; ``{step_deg}`` is filled by the
# consumer via ``.format(step_deg=...)``.
ACTION_HELP_TEMPLATE: str = (
    "Each unit = {step_deg}°; N is a signed integer (default +1).\n"
    "  turntable N — spin around the vertical axis (+ = left, − = right).\n"
    "  tilt N      — tilt around the horizontal axis (+ = forward, − = backward).\n"
    "  roll N      — roll around the line of sight (+ = clockwise, − = counter-clockwise)."
)


@dataclass(frozen=True)
class RotationState:
    """StateNode for FD: world-frame quaternion (wxyz), rounded for hashability.

    Lives here (not in env or graph) so all three modules — env state I/O,
    graph topology, hard-negative sampler — share a single import site and
    avoid circular dependencies.
    """

    quat: tuple[float, float, float, float]

    @classmethod
    def from_tensor(cls, q: torch.Tensor) -> "RotationState":
        # Canonicalize hemisphere (w ≥ 0) to dedupe q vs. -q.
        if q[0].item() < 0:
            q = -q
        return cls(quat=tuple(round(float(x), 4) for x in q))
