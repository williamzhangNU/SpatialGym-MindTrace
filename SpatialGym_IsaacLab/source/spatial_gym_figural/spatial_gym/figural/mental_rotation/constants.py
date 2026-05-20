"""Shared primitives for the Mental Rotation task."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from spatial_gym.core import StateNode, make_act_idx
# Re-export scene geometry (scene is the single source of truth).
from spatial_gym.core.scenes.mental_rotation_studio import CAMERA_EYE, OBJECT_CENTER

__all__ = ["CAMERA_EYE", "OBJECT_CENTER"]

# Camera at -X looking +X (X = line of sight, Z = up) — ACTION_HELP_TEMPLATE
# below uses viewer-relative wording that depends on this convention.

# Action name → world-frame rotation axis.
ROTATION_AXES: dict[str, tuple[float, float, float]] = {
    "yaw":   (0.0, 0.0, 1.0),  # vertical (camera up)
    "pitch": (0.0, 1.0, 0.0),  # horizontal (camera left-right)
    "roll":  (1.0, 0.0, 0.0),  # line of sight (camera forward = +X)
}

# Agent-facing actions; the signed multiplier (default +1) carries direction.
ACTIONS: tuple[str, ...] = (*ROTATION_AXES, "done")
# Matches BaseMultiTurnVLMEnv's tensor layout ([NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# (action_name, optional signed multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})\b(?:\s*([+-]?\d+))?",
    re.IGNORECASE,
)

# Shared action help; consumer fills ``{step_deg}``. Directions are
# viewer-centric per the camera convention above.
ACTION_HELP_TEMPLATE: str = (
    "Each unit = {step_deg}°; N is a signed integer (default +1). "
    "All directions are from your (the viewer's) point of view.\n"
    "  yaw N   — spin around the vertical axis (N>0: object turns to your right; N<0: to your left).\n"
    "  pitch N — tilt around the horizontal axis (N>0: top tips away from you; N<0: top tips toward you).\n"
    "  roll N  — rotate around the line of sight (N>0: clockwise; N<0: counter-clockwise)."
)


@dataclass(frozen=True)
class RotationState(StateNode):
    """Per-env world-frame quaternion (wxyz), rounded for hashability.

    Lives here (not in env or graph) so env state I/O, graph topology, and
    the hard-negative sampler share a single import site without circular deps.
    """

    quat: tuple[float, float, float, float]

    @classmethod
    def from_tensor(cls, q: torch.Tensor) -> RotationState:
        # Canonicalize hemisphere (w ≥ 0) to dedupe q vs. -q.
        if q[0].item() < 0:
            q = -q
        return cls(quat=tuple(round(float(x), 4) for x in q))

    @classmethod
    def from_tensors(
        cls, buffers: Mapping[str, torch.Tensor], ids: torch.Tensor,
    ) -> list[RotationState]:
        """Route per-env decode through :meth:`from_tensor` for hemisphere fix + 4dp rounding (hash-stable distractor dedupe)."""
        return [cls.from_tensor(buffers["quat"][i]) for i in ids.tolist()]
