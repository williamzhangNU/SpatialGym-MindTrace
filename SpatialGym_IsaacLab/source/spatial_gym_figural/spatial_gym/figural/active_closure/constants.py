"""Constants for the Active Closure task."""

from __future__ import annotations

import re

from spatial_gym.core import make_act_idx

# Scene geometry
OBJECT_CENTER = (0.0, 0.0, 0.5)
CAMERA_DISTANCE: float = 3.5

# 6 fixed viewpoints — octahedron vertices (±X, ±Y, ±Z)
# Bottom direction is slightly offset from pure -Z to avoid look-at degeneracy
# (cross(up=(0,0,1), forward=(0,0,1)) = 0 when camera looks straight up along Z).
CAMERA_DIRECTIONS: list[tuple[float, float, float]] = [
    (1, 0, 0),      # 0: front  (+X)
    (-1, 0, 0),     # 1: back   (-X)
    (0, 1, 0),      # 2: right  (+Y)
    (0, -1, 0),     # 3: left   (-Y)
    (0, 0, 1),      # 4: top    (+Z)
    (0.001, 0, -1),  # 5: bottom (-Z, nudged to avoid up-axis degeneracy)
]
NUM_VIEWPOINTS = len(CAMERA_DIRECTIONS)

# Agent-facing actions (``NOOP`` auto-prepended by BaseMultiTurnVLMEnv at index 0).
ACTIONS: tuple[str, ...] = ("view", "reveal", "done")
# Action name → tensor index (matches BaseMultiTurnVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex for parsing: captures (action_name, optional_arg).
# ``view N`` → arg is the viewpoint digit; ``done LETTER`` → arg is the letter;
# ``reveal`` → arg is None.
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s+(\S+))?",
    re.IGNORECASE,
)

# Difficulty presets: difficulty → removal_rate
DIFFICULTY_PRESETS: dict[int, float] = {
    1: 0.4,
    2: 0.6,
    3: 0.8,
}
