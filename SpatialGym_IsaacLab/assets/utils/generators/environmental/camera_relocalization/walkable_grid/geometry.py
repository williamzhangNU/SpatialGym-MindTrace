"""Shared geometry helpers, data types, and constants for walkable grid computation."""

from __future__ import annotations

import math
import re
from typing import NamedTuple


# -- Constants --

# Height threshold: objects with bottom above this are ignored (ceiling lights, etc.)
NAV_HEIGHT = 1.6

# Structural elements to always exclude (not furniture obstacles)
STRUCTURAL_NAMES = re.compile(
    r"^(floor|wall|door|doorsill|ceiling|window)",
    re.IGNORECASE,
)

# Max z_bottom for an object to be considered a floor-level obstacle.
FLOOR_Z_THRESHOLD = 0.15

# Minimum XY footprint area (m²) to be considered an obstacle.
MIN_OBSTACLE_AREA = 0.05

# Room types to EXCLUDE from walkable area
OUTDOOR_TYPES: set[str] = {"balcony", "terrace", "unknown", "outdoor", "exterior"}

# Wall margin: shrink room polygons by this amount for walkability
WALL_MARGIN = 0.1

# Obstacle margin: expand furniture AABB by this amount for walkability
OBSTACLE_MARGIN = 0.15


# -- Data types --

class Footprint(NamedTuple):
    """Axis-aligned bounding box of an object's XY footprint."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float


class Obstacle(NamedTuple):
    """Axis-aligned bounding box of an object's XY footprint with height."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_top: float  # top of obstacle in world frame


# -- Geometry helpers --

def point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def shrink_polygon(
    polygon: list[list[float]], margin: float,
) -> list[list[float]]:
    """Shrink a polygon inward by ``margin`` metres (simple normal offset)."""
    n = len(polygon)
    if n < 3 or margin <= 0:
        return polygon

    edges: list[tuple[float, float, float, float]] = []
    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-9:
            edges.append((0, 0, dx, dy))
            continue
        nx, ny = -dy / length, dx / length
        edges.append((nx, ny, dx, dy))

    # Detect orientation via shoelace signed area
    signed_area = 0.0
    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        signed_area += x0 * y1 - x1 * y0
    if signed_area < 0:  # CW → flip normals
        edges = [(-nx, -ny, dx, dy) for nx, ny, dx, dy in edges]

    shrunk: list[list[float]] = []
    for i in range(n):
        nx0, ny0, _, _ = edges[i]
        ax, ay = polygon[i][0] + nx0 * margin, polygon[i][1] + ny0 * margin
        bx, by = polygon[(i + 1) % n][0] + nx0 * margin, polygon[(i + 1) % n][1] + ny0 * margin
        j = (i + 1) % n
        nx1, ny1, _, _ = edges[j]
        cx, cy = polygon[j][0] + nx1 * margin, polygon[j][1] + ny1 * margin
        dx2, dy2 = polygon[(j + 1) % n][0] + nx1 * margin, polygon[(j + 1) % n][1] + ny1 * margin
        d1x, d1y = bx - ax, by - ay
        d2x, d2y = dx2 - cx, dy2 - cy
        denom = d1x * d2y - d1y * d2x
        if abs(denom) < 1e-12:
            shrunk.append([bx, by])
        else:
            t = ((cx - ax) * d2y - (cy - ay) * d2x) / denom
            shrunk.append([ax + t * d1x, ay + t * d1y])

    if len(shrunk) < 3:
        return polygon
    return shrunk


def rotated_aabb(
    cx: float, cy: float, hx: float, hy: float, angle: float,
    z_top: float | None = None,
) -> Footprint | Obstacle:
    """Compute axis-aligned bounding box of a rotated rectangle.

    Args:
        cx, cy: Center position.
        hx, hy: Half-extents (half-width, half-height).
        angle: Rotation angle in radians (CCW).
        z_top: If provided, return Obstacle with height; otherwise Footprint.
    """
    cos_a = abs(math.cos(angle))
    sin_a = abs(math.sin(angle))
    rx = hx * cos_a + hy * sin_a
    ry = hx * sin_a + hy * cos_a
    if z_top is not None:
        return Obstacle(cx - rx, cx + rx, cy - ry, cy + ry, z_top)
    return Footprint(cx - rx, cx + rx, cy - ry, cy + ry)


def quat_to_yaw(w: float, x: float, y: float, z: float) -> float:
    """Extract yaw (rotation around Z axis) from quaternion (w, x, y, z)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def point_in_footprint(px: float, py: float, fp: Footprint) -> bool:
    """Check if point (px, py) is inside a footprint AABB."""
    return fp.x_min <= px <= fp.x_max and fp.y_min <= py <= fp.y_max
