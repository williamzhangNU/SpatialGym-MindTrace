"""InteriorAgent dataset — polygon, obstacle, and door extraction."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .geometry import (
    FLOOR_Z_THRESHOLD,
    MIN_OBSTACLE_AREA,
    OUTDOOR_TYPES,
    STRUCTURAL_NAMES,
    Obstacle,
    quat_to_yaw,
    rotated_aabb,
)


def extract_polygons(
    scene_dir: Path, filter_outdoor: bool = True,
) -> list[list[list[float]]]:
    """Extract room polygons from ``rooms.json`` (InteriorAgent format)."""
    rooms_json = scene_dir / "rooms.json"
    if not rooms_json.exists():
        return []
    with open(rooms_json) as f:
        rooms = json.load(f)
    polygons: list[list[list[float]]] = []
    for room in rooms:
        room_type = room.get("room_type", "").lower()
        if filter_outdoor and any(t in room_type for t in OUTDOOR_TYPES):
            continue
        poly = room.get("polygon", [])
        if len(poly) >= 3:
            polygons.append(poly)
    return polygons


def extract_obstacles(scene_dir: Path) -> list[Obstacle]:
    """Extract object footprints with height from USDA scene + pxr mesh bbox.

    1. Parse USDA text to extract all Xform transforms.
    2. Use pxr to load each mesh USD and get intrinsic bounding box.
    3. Compute world XY footprint + z_top from translate + orient + scale + intrinsic bbox.
    """
    usda_files = list(scene_dir.glob("*.usda"))
    if not usda_files:
        print(f"  [WARN] No USDA file found in {scene_dir}")
        return []
    usda_path = usda_files[0]

    usda_text = usda_path.read_text()

    xform_pattern = re.compile(
        r'def Xform "(\w+)" \(\s*\n'
        r'\s+prepend references = @\./Meshes/(\w+\.usd)@\s*\n'
        r'\s*\)\s*\n'
        r'\s*\{\s*\n'
        r'\s+quatf xformOp:orient = \(([^)]+)\)\s*\n'
        r'\s+float3 xformOp:scale = \(([^)]+)\)\s*\n'
        r'\s+double3 xformOp:translate = \(([^)]+)\)',
    )

    objects: list[tuple[str, str, list[float], list[float], list[float]]] = []
    for m in xform_pattern.finditer(usda_text):
        name = m.group(1)
        mesh_file = m.group(2)
        orient = [float(x.strip()) for x in m.group(3).split(",")]
        scale = [float(x.strip()) for x in m.group(4).split(",")]
        translate = [float(x.strip()) for x in m.group(5).split(",")]
        objects.append((name, mesh_file, orient, scale, translate))

    if not objects:
        return []

    try:
        from pxr import Usd, UsdGeom  # noqa: F401
        has_pxr = True
    except ImportError:
        has_pxr = False
        print("  [WARN] pxr not available — skipping mesh bbox extraction for InteriorAgent")
        print("         Run with IsaacSim Python for full furniture detection.")

    mesh_bbox_cache: dict[str, tuple[float, float, float, float, float, float] | None] = {}

    obstacles: list[Obstacle] = []
    for name, mesh_file, orient, scale, translate in objects:
        if STRUCTURAL_NAMES.match(name):
            continue

        tx, ty, tz = translate
        w, qx, qy, qz = orient
        sx, sy, sz = scale

        if has_pxr and mesh_file not in mesh_bbox_cache:
            mesh_path = scene_dir / "Meshes" / mesh_file
            if mesh_path.exists():
                try:
                    stage = Usd.Stage.Open(str(mesh_path))
                    root_prim = stage.GetDefaultPrim()
                    if root_prim:
                        bbox_cache = UsdGeom.BBoxCache(
                            Usd.TimeCode.Default(), ["default", "render"],
                        )
                        bbox = bbox_cache.ComputeWorldBound(root_prim)
                        rng = bbox.ComputeAlignedRange()
                        mi = rng.GetMin()
                        ma = rng.GetMax()
                        mesh_bbox_cache[mesh_file] = (
                            float(mi[0]), float(mi[1]), float(mi[2]),
                            float(ma[0]), float(ma[1]), float(ma[2]),
                        )
                    else:
                        mesh_bbox_cache[mesh_file] = None
                except Exception:
                    mesh_bbox_cache[mesh_file] = None
            else:
                mesh_bbox_cache[mesh_file] = None
        elif not has_pxr:
            mesh_bbox_cache[mesh_file] = None

        mesh_bb = mesh_bbox_cache.get(mesh_file)
        if mesh_bb is None:
            continue

        bb_min_x, bb_min_y, bb_min_z, bb_max_x, bb_max_y, bb_max_z = mesh_bb

        z_bottom = tz + bb_min_z * abs(sz)
        if z_bottom > FLOOR_Z_THRESHOLD:
            continue

        z_top = tz + bb_max_z * abs(sz)
        hx = (bb_max_x - bb_min_x) / 2 * abs(sx)
        hy = (bb_max_y - bb_min_y) / 2 * abs(sy)

        if hx * hy * 4 < MIN_OBSTACLE_AREA:
            continue

        yaw = quat_to_yaw(w, qx, qy, qz)
        obstacles.append(rotated_aabb(tx, ty, hx, hy, yaw, z_top=z_top))

    print(f"  {len(obstacles)} furniture obstacles extracted ({len(objects)} objects total)")
    return obstacles


def extract_doors(scene_dir: Path) -> list[tuple[float, float]]:
    """Extract door XY positions from USDA scene file.

    Finds all ``door_NNNN`` Xform entries (not door_handle, not doorsill)
    and returns their XY positions.
    """
    usda_files = list(scene_dir.glob("*.usda"))
    if not usda_files:
        return []
    usda_text = usda_files[0].read_text()

    door_pattern = re.compile(
        r'def Xform "door_(\d+)" \(\s*\n'
        r'\s+prepend references = @[^@]+@\s*\n'
        r'\s*\)\s*\n'
        r'\s*\{\s*\n'
        r'(?:\s+\w+ [^=]+ = [^\n]+\n)*?'
        r'\s+double3 xformOp:translate = \(([^)]+)\)',
    )

    doors: list[tuple[float, float]] = []
    for m in door_pattern.finditer(usda_text):
        coords = [float(x.strip()) for x in m.group(2).split(",")]
        doors.append((coords[0], coords[1]))

    return doors
