"""InternScenes-Gen dataset — polygon and obstacle extraction."""

from __future__ import annotations

import json
from pathlib import Path

from .geometry import (
    FLOOR_Z_THRESHOLD,
    MIN_OBSTACLE_AREA,
    Obstacle,
    rotated_aabb,
)


def extract_polygons(scene_dir: Path) -> list[list[list[float]]]:
    """Extract floor polygon from ``StructureMesh/boundary_points.json``."""
    bp_path = scene_dir / "StructureMesh" / "boundary_points.json"
    if not bp_path.exists():
        return []
    with open(bp_path) as f:
        points_3d = json.load(f)
    polygon = [[pt[0], pt[1]] for pt in points_3d]
    if len(polygon) < 3:
        return []
    return [polygon]


def extract_obstacles(scene_dir: Path) -> list[Obstacle]:
    """Extract ground-level object footprints from ``layout.json``.

    bbox format: [cx, cy, cz, sx, sy, sz, rz, rx, ry]
    sx/sy/sz are half-extents.
    """
    layout_path = scene_dir / "layout.json"
    if not layout_path.exists():
        return []
    with open(layout_path) as f:
        objects = json.load(f)

    obstacles: list[Obstacle] = []
    for obj in objects:
        bbox = obj.get("bbox")
        if not bbox or len(bbox) < 7:
            continue
        cx, cy, cz = bbox[0], bbox[1], bbox[2]
        sx, sy, sz = bbox[3], bbox[4], bbox[5]
        rz = bbox[6]

        z_bottom = cz - sz
        if z_bottom > FLOOR_Z_THRESHOLD:
            continue

        category = obj.get("category", "").lower()
        if category in ("light", "window", "door", "picture", "mirror", "carpet"):
            continue

        if sx * sy * 4 < MIN_OBSTACLE_AREA:
            continue

        z_top = cz + sz
        obstacles.append(rotated_aabb(cx, cy, sx, sy, rz, z_top=z_top))

    return obstacles
