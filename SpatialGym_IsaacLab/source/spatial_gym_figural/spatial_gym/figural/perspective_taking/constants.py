"""Constants for the Perspective Taking (T3) task."""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Camera orbital model
# ---------------------------------------------------------------------------

SCENE_CENTER = (0.0, 0.0, 0.0)
CAMERA_DISTANCE = 3.5
AZIMUTH_STEP_DEG = 30.0
ELEVATION_STEP_DEG = 30.0
# Elevation starts at 30° (not 0°) — a 0° camera sits level with the floor
# tiles, causing all objects in the scene to be fully occluded.
MIN_ELEVATION_DEG = 30.0
MAX_ELEVATION_DEG = 90.0
NUM_AZ_STEPS = 12   # 0, 30, ..., 330
NUM_EL_STEPS = 3    # 30, 60, 90
NUM_VIEWPOINTS = NUM_AZ_STEPS * NUM_EL_STEPS  # 36

# ---------------------------------------------------------------------------
# Action set: ["+az", "-az", "+el", "-el", "submit"]
# ---------------------------------------------------------------------------

AZ_PLUS_IDX = 0
AZ_MINUS_IDX = 1
EL_PLUS_IDX = 2
EL_MINUS_IDX = 3
SUBMIT_IDX = 4

# ---------------------------------------------------------------------------
# Difficulty -> (min_az_deg, max_az_deg, min_el_steps, max_el_steps)
# Azimuth offset sampled uniformly in [min_az_deg, max_az_deg] (degrees).
# Elevation offset sampled uniformly in [min_el_steps, max_el_steps] (steps of
# ELEVATION_STEP_DEG), then clamped to [MIN_ELEVATION_DEG, MAX_ELEVATION_DEG].
# ---------------------------------------------------------------------------

DIFFICULTY_RANGES: dict[int, tuple[int, int, int, int]] = {
    1: (30,  60,  0, 1),   # az 1–2 steps; el 0–1 steps
    2: (90,  120, 1, 1),   # az 3–4 steps; el 1 step
    3: (150, 180, 1, 2),   # az 5–6 steps; el 1–2 steps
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
