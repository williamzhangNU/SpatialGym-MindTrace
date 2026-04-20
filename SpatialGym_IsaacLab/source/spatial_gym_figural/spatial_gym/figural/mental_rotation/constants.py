"""Constants for the Mental Rotation task."""

from __future__ import annotations

import re

from spatial_gym.core import make_act_idx

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)
CAMERA_EYE = (-3.0, 0.0, 0.5)

# Agent-facing actions. Direction sign folds into the text-parsed signed
# multiplier (e.g. ``turntable 3`` → mult=+3; ``turntable -1`` → mult=-1).
ACTIONS: tuple[str, ...] = ("turntable", "tilt", "roll", "done")
# Action name → tensor index (matches BaseVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: (action_name, optional signed multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*(-?\d+))?",
    re.IGNORECASE,
)
