"""Constants for the Perspective Taking (T3) task."""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Camera orbital model
# ---------------------------------------------------------------------------

SCENE_CENTER = (0.0, 0.0, 0.0)
CAMERA_DISTANCE = 3.5
AZIMUTH_STEP_DEG = 30.0
ELEVATION_STEP_DEG = 15.0
MIN_ELEVATION_DEG = 15.0
MAX_ELEVATION_DEG = 75.0
NUM_AZ_STEPS = 12   # 0, 30, ..., 330
NUM_EL_STEPS = 5    # 15, 30, 45, 60, 75
NUM_VIEWPOINTS = NUM_AZ_STEPS * NUM_EL_STEPS  # 60

NUM_CANDIDATES = 4

# Avatar marker placed closer than camera so it is visible in the scene
AVATAR_MARKER_DISTANCE = 2.0

# ---------------------------------------------------------------------------
# Action set: ["noop", "+az", "-az", "+el", "-el",
#              "submit_1", "submit_2", "submit_3", "submit_4"]
# ---------------------------------------------------------------------------

NOOP_IDX = 0
AZ_PLUS_IDX = 1
AZ_MINUS_IDX = 2
EL_PLUS_IDX = 3
EL_MINUS_IDX = 4
SUBMIT_BASE_IDX = 5  # submit_1=5, submit_2=6, submit_3=7, submit_4=8

# ---------------------------------------------------------------------------
# Difficulty -> angular difference (degrees) between agent start and avatar
# ---------------------------------------------------------------------------

DIFFICULTY_RANGES: dict[int, tuple[int, int]] = {
    1: (30, 60),
    2: (90, 120),
    3: (150, 180),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def spherical_to_cartesian(
    az_deg: float, el_deg: float, distance: float,
    center: tuple[float, float, float] = SCENE_CENTER,
) -> tuple[float, float, float]:
    """Convert spherical coordinates to cartesian position."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    x = center[0] + distance * math.cos(el) * math.cos(az)
    y = center[1] + distance * math.cos(el) * math.sin(az)
    z = center[2] + distance * math.sin(el)
    return (x, y, z)


def all_viewpoints() -> list[tuple[float, float]]:
    """Return all discrete (azimuth, elevation) viewpoints."""
    vps = []
    for az_i in range(NUM_AZ_STEPS):
        for el_i in range(NUM_EL_STEPS):
            el = MIN_ELEVATION_DEG + el_i * ELEVATION_STEP_DEG
            vps.append((az_i * AZIMUTH_STEP_DEG, el))
    return vps
