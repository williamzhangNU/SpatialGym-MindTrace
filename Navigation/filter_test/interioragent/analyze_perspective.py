#!/usr/bin/env python3
"""
Analyze good vs bad Perspective cameras: check if camera is in living room.
"""
import json
import re
from pathlib import Path

DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InteriorAgent")
GOOD = ["0003", "0020", "0022", "0032", "0033", "0034", "0035", "0036", "0037", "0038", "0040", "0042", "0043", "0065", "0066", "0067"]
PATCHED = ["0004", "0008", "0009", "0021", "0024", "0025", "0026", "0030", "0031"]


def point_in_polygon(px, py, polygon):
    n = len(polygon)
    inside, j = False, n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def get_perspective(usda_path):
    text = usda_path.read_text()
    m = re.search(
        r"dictionary Perspective = \{\s*double3 position = \(([^)]+)\)\s*double3 target = \(([^)]+)\)",
        text,
    )
    if not m:
        return None
    pos = [float(x.strip()) for x in m.group(1).split(",")]
    tgt = [float(x.strip()) for x in m.group(2).split(",")]
    return pos, tgt


def get_living_room(rooms_path):
    data = json.loads(rooms_path.read_text())
    for r in data:
        if "living" in r.get("room_type", "").lower():
            return r["polygon"]
    return None


def centroid(poly):
    n = len(poly)
    return sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n


def main():
    print("=== GOOD scenes (original Perspective) ===\n")
    print(f"{'scene':<12} {'pos (x,y,z)':<35} {'tgt (x,y,z)':<35} {'pos in LR?':<10} {'tgt in LR?':<10} {'LR centroid':<20}")
    print("-" * 130)
    for sid in GOOD:
        scene_id = f"kujiale_{sid}"
        usda = DATA_ROOT / scene_id / f"{scene_id}.usda"
        rooms = DATA_ROOT / scene_id / "rooms.json"
        if not usda.exists() or not rooms.exists():
            print(f"{scene_id}: missing")
            continue
        pos, tgt = get_perspective(usda)
        lr_poly = get_living_room(rooms)
        if not lr_poly:
            print(f"{scene_id}: no living room")
            continue
        pos_in = point_in_polygon(pos[0], pos[1], lr_poly)
        tgt_in = point_in_polygon(tgt[0], tgt[1], lr_poly)
        cx, cy = centroid(lr_poly)
        print(f"{scene_id:<12} ({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f})  ({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f})  {str(pos_in):<10} {str(tgt_in):<10} ({cx:.1f},{cy:.1f})")

    print("\n=== PATCHED scenes (our bbox camera) ===\n")
    print(f"{'scene':<12} {'pos (x,y,z)':<35} {'tgt (x,y,z)':<35} {'pos in LR?':<10} {'tgt in LR?':<10} {'LR centroid':<20}")
    print("-" * 130)
    for sid in PATCHED:
        scene_id = f"kujiale_{sid}"
        usda = DATA_ROOT / scene_id / f"{scene_id}.usda"
        rooms = DATA_ROOT / scene_id / "rooms.json"
        if not usda.exists() or not rooms.exists():
            print(f"{scene_id}: missing")
            continue
        pos, tgt = get_perspective(usda)
        lr_poly = get_living_room(rooms)
        if not lr_poly:
            print(f"{scene_id}: no living room")
            continue
        pos_in = point_in_polygon(pos[0], pos[1], lr_poly)
        tgt_in = point_in_polygon(tgt[0], tgt[1], lr_poly)
        cx, cy = centroid(lr_poly)
        print(f"{scene_id:<12} ({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f})  ({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f})  {str(pos_in):<10} {str(tgt_in):<10} ({cx:.1f},{cy:.1f})")

    print("\n=== Pattern: good cameras ===")
    print("- pos/tgt typically IN living room or target in LR")
    print("- z: pos often 1.1-1.9, tgt 0.6-1.5")
    print("- look direction: camera->target crosses room interior")


if __name__ == "__main__":
    main()
