"""CLEVR Spatial task — shared constants."""

from __future__ import annotations

import numpy as np

# Camera: elevated view looking down at the tabletop center
CAMERA_EYE = (0.0, -3.5, 3.0)
OBJECT_CENTER = (0.0, 0.0, 0.0)

# --------------------------------------------------------------------------
# CLEVR object vocabulary
# --------------------------------------------------------------------------

SHAPES: list[str] = ["cube", "sphere", "cylinder"]

SIZE_TO_RADIUS: dict[str, float] = {
    "small": 0.18,
    "large": 0.28,
}

MATERIALS: list[str] = ["rubber", "metal"]

COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "gray":   (0.50, 0.50, 0.50),
    "red":    (0.85, 0.20, 0.20),
    "blue":   (0.20, 0.30, 0.90),
    "green":  (0.20, 0.80, 0.30),
    "brown":  (0.65, 0.40, 0.24),
    "purple": (0.60, 0.25, 0.85),
    "cyan":   (0.20, 0.85, 0.85),
    "yellow": (0.90, 0.85, 0.15),
}

COLOR_NAMES: list[str] = list(COLORS_RGB.keys())

# Material visual properties: (roughness, metallic)
MATERIAL_PROPS: dict[str, tuple[float, float]] = {
    "metal":  (0.15, 1.0),
    "rubber": (0.85, 0.0),
}

# --------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------

MIN_DIST: float = 0.20        # minimum gap between surfaces
MARGIN: float = 0.30          # directional margin for relationship clarity
PLACEMENT_BOUND: float = 1.2  # objects placed in [-bound, bound]^2
MAX_RETRIES: int = 80         # per-object placement attempts

MIN_OBJECTS: int = 3
MAX_OBJECTS: int = 8

# --------------------------------------------------------------------------
# Spatial relationships
# --------------------------------------------------------------------------

DIRECTION_VECS: dict[str, np.ndarray] = {
    "left":   np.array([-1.0, 0.0]),
    "right":  np.array([ 1.0, 0.0]),
    "front":  np.array([ 0.0,  1.0]),
    "behind": np.array([ 0.0, -1.0]),
}

RELATION_NAMES: list[str] = list(DIRECTION_VECS.keys())
