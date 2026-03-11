#!/usr/bin/env python3
"""
Patch Perspective camera in InteriorAgent USDA files.

Uses rooms.json living room: camera and target both INSIDE living room polygon
(same pattern as good original Perspective cameras).
No Isaac Sim required.

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation
    python3 filter_test/interioragent/patch_perspective_usda.py

Scenes to patch: 4, 8, 9, 21, 24, 25, 26, 30, 31
"""

import json
import re
from pathlib import Path

DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InteriorAgent")

PATCH_SCENES = [
    "kujiale_0004", "kujiale_0008", "kujiale_0009", "kujiale_0021",
    "kujiale_0024", "kujiale_0025", "kujiale_0026", "kujiale_0030", "kujiale_0031",
]


def point_in_polygon(px: float, py: float, polygon: list) -> bool:
    n = len(polygon)
    inside, j = False, n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def polygon_centroid(polygon: list) -> tuple[float, float]:
    n = len(polygon)
    return sum(p[0] for p in polygon) / n, sum(p[1] for p in polygon) / n


def get_living_room_polygon(scene_dir: Path) -> list | None:
    rooms_path = scene_dir / "rooms.json"
    if not rooms_path.exists():
        return None
    data = json.loads(rooms_path.read_text())
    for r in data:
        if "living" in r.get("room_type", "").lower():
            poly = r.get("polygon", [])
            if len(poly) >= 3:
                return poly
    return None


def camera_from_living_room(polygon: list) -> tuple[list[float], list[float]]:
    """
    Camera in upper-right corner, height ~2m. Not too corner (avoid window).
    Target: (camera + farthest) / 2 or centroid.
    """
    cx, cy = polygon_centroid(polygon)
    eye_z = 2.0
    tgt_z = 1.3

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # 1.2m from wall — in corner but not too close (avoid window)
    inset = 1.2
    candidates = [
        (x_max - inset, y_max - inset),  # upper-right
        (x_min + inset, y_max - inset),  # upper-left
    ]
    cam_x, cam_y = cx, cy
    for px, py in candidates:
        if point_in_polygon(px, py, polygon):
            cam_x, cam_y = px, py
            break
    else:
        # L-shape: walk from centroid toward upper-right corner
        for t in [0.3, 0.5, 0.7]:
            px = cx + t * ((x_max - inset) - cx)
            py = cy + t * ((y_max - inset) - cy)
            if point_in_polygon(px, py, polygon):
                cam_x, cam_y = px, py
                break

    # Target: (camera + farthest) / 2, both in SAME ARM for L-shapes (no view across corner wall).
    # Same arm = vertices within 2m of camera y (same horizontal band)
    same_arm = [p for p in polygon if abs(p[1] - cam_y) < 2.0]
    verts = same_arm if len(same_arm) >= 2 else polygon
    farthest = max(verts, key=lambda p: (p[0] - cam_x) ** 2 + (p[1] - cam_y) ** 2)
    # Try 0.5, 0.6, 0.4 blend to find a target inside polygon
    tgt_x, tgt_y = cx, cy
    for blend in [0.5, 0.6, 0.4, 0.7, 0.3]:
        tx = (1 - blend) * cam_x + blend * farthest[0]
        ty = (1 - blend) * cam_y + blend * farthest[1]
        if point_in_polygon(tx, ty, polygon):
            tgt_x, tgt_y = tx, ty
            break
    else:
        if same_arm:
            tgt_x = sum(p[0] for p in same_arm) / len(same_arm)
            tgt_y = sum(p[1] for p in same_arm) / len(same_arm)

    position = [cam_x, cam_y, eye_z]
    target = [tgt_x, tgt_y, tgt_z]
    return position, target


def patch_usda(usda_path: Path, scene_dir: Path) -> bool:
    polygon = get_living_room_polygon(scene_dir)
    if not polygon:
        print(f"  [skip] No living room: {usda_path.parent.name}")
        return False
    position, target = camera_from_living_room(polygon)

    text = usda_path.read_text(encoding="utf-8", errors="replace")
    pos_str = f"({position[0]}, {position[1]}, {position[2]})"
    tgt_str = f"({target[0]}, {target[1]}, {target[2]})"

    pattern = (
        r"dictionary\s+Perspective\s*=\s*\{\s*"
        r"double3\s+position\s*=\s*\([^)]+\)\s*"
        r"double3\s+target\s*=\s*\([^)]+\)"
    )
    match = re.search(pattern, text)
    if not match:
        print(f"  [skip] No Perspective block: {usda_path.name}")
        return False

    old_block = match.group(0)
    new_block = (
        "dictionary Perspective = {\n"
        f"                double3 position = {pos_str}\n"
        f"                double3 target = {tgt_str}"
    )
    new_text = text.replace(old_block, new_block)
    usda_path.write_text(new_text, encoding="utf-8")
    print(f"  [ok] {usda_path.name}")
    return True


def main():
    for scene_id in PATCH_SCENES:
        scene_dir = DATA_ROOT / scene_id
        usda = scene_dir / f"{scene_id}.usda"
        if not usda.exists():
            usda = scene_dir / f"{scene_id}.usd"
        if not usda.exists():
            print(f"  [skip] Not found: {scene_id}")
            continue
        patch_usda(usda, scene_dir)
    print("Done.")


if __name__ == "__main__":
    main()
