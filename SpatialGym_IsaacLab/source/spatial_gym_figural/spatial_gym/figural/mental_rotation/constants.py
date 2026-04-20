"""Constants for the Mental Rotation task."""

from __future__ import annotations

import re

import torch

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)
CAMERA_EYE = (-3.0, 0.0, 0.5)

# Agent-facing actions (``noop`` auto-prepended by BaseVLMEnv at index 0).
# Direction sign folds into the text-parsed signed multiplier
# (e.g. ``turntable 3`` → idx=turntable, mult=+3; ``turntable -1`` → mult=-1).
ACTIONS: tuple[str, ...] = ("turntable", "tilt", "roll", "done")
# Name → 1-based tensor index; the only source of truth for action indices.
ACT_IDX: dict[str, int] = {a: i + 1 for i, a in enumerate(ACTIONS)}

# Single regex: (action_name, optional signed multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*(-?\d+))?",
    re.IGNORECASE,
)

# Rotation axis per action. Rows for ``noop`` / ``done`` are dummies — the
# multiplier is 0 at step-time so any unit vector works.
_AXIS_OF: dict[str, tuple[float, float, float]] = {
    "noop":      (0, 0, 1),
    "turntable": (0, 0, 1),  # Z (vertical)
    "tilt":      (0, 1, 0),  # Y (horizontal)
    "roll":      (1, 0, 0),  # X (line of sight)
    "done":      (0, 0, 1),
}
# Ordered (noop, *ACTIONS) so row index == action tensor index.
AXES = torch.tensor(
    [_AXIS_OF[a] for a in ("noop", *ACTIONS)], dtype=torch.float32,
)
