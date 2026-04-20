"""Constants for the Perspective Taking (T3) task.

Grid model: camera position is a discrete ``(az_idx, el_idx)`` pair on a
spherical grid whose size and step are derived from ``step_deg`` and the
fixed ``MAX_ELEVATION_DEG``. Elevation floor is fixed at ``MIN_EL_OFFSET_DEG``
(a tiny positive tilt used when ``el_idx == 0`` so the camera stays above
the floor; invisible to the agent). Azimuth wraps; elevation is bounded.
"""

from __future__ import annotations

import re

# Scene geometry
SCENE_CENTER = (0.0, 0.0, 0.0)
CAMERA_DISTANCE = 3.5

# Elevation envelope (fixed — do not expose via EnvCfg).
MAX_ELEVATION_DEG: float = 90.0
# Real camera elevation used when el_idx == 0 (agent-visible 0°). Kept small
# so the tilt is imperceptible while still keeping the camera above the floor.
MIN_EL_OFFSET_DEG: float = 3.0

# Agent-facing actions (``noop`` auto-prepended by BaseVLMEnv at index 0).
# Direction sign lives in the text-parsed multiplier
# (e.g. ``az 2`` → idx=az, mult=+2; ``az -1`` → idx=az, mult=-1).
ACTIONS: tuple[str, ...] = ("az", "el", "done")
# Name → 1-based tensor index; the only source of truth for action indices.
ACT_IDX: dict[str, int] = {a: i + 1 for i, a in enumerate(ACTIONS)}

# Single regex: (action_name, optional signed multiplier).
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*(-?\d+))?",
    re.IGNORECASE,
)

# Difficulty → (min_az_steps, max_az_steps, min_el_steps, max_el_steps).
# Offsets are sampled uniformly in these inclusive ranges (step units).
DIFFICULTY_RANGES: dict[int, tuple[int, int, int, int]] = {
    1: (1, 2, 0, 1),
    2: (3, 4, 1, 1),
    3: (5, 6, 1, 2),
}
