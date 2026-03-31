"""Walkable grid pre-computation for navigation scenes.

Generates a ``walkable_cells.json`` file per scene that encodes:
- Which discrete grid cells (ix, iy) are navigable (inside room polygons,
  no furniture obstacles).
- Per-cell room membership (which room polygon(s) contain the cell).
- Per-cell 4-direction adjacency (east/north/west/south connectivity).

Cross-wall movement is prevented via room_id checks: two adjacent cells
can connect only if they share at least one common room polygon.
Door bridge cells (InteriorAgent only) are added at door positions to
allow cross-room traversal through doorways.

Supported dataset types
-----------------------
- **interioragent**: rooms.json polygons + USDA object transforms + pxr mesh
  bbox extraction + door bridge from door_* objects.
- **internscenes-gen**: StructureMesh/boundary_points.json + layout.json
  object bboxes.
- **scenesmith**: room_geometry SDF + house.dmd.yaml room frames + furniture
  positions from YAML.

Data format (walkable_cells.json)
----------------------------------
{
    "step":      0.5,
    "cells":     [[ix, iy], ...],
    "room_ids":  {"ix,iy": [0], ...},
    "adjacency": {"ix,iy": [1, 0, 1, 1], ...}
}

Usage
-----
::

    # InteriorAgent (needs pxr for mesh bbox — use IsaacSim Python)
    PXR_DIR=... python walkable_grid.py --scene-dir /path/to/scene --step 0.5

    # InternScenes-Gen
    python3 walkable_grid.py --scene-dir /path/to/scene --step 0.5 --dataset-type internscenes-gen

    # SceneSmith
    python3 walkable_grid.py --scene-dir /path/to/scene --step 0.5 --dataset-type scenesmith

    # Batch
    python3 walkable_grid.py --dataset-dir /path/to/dataset --step 0.5 --dataset-type internscenes-gen
"""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import NamedTuple

# Height threshold: objects with bottom above this are ignored (ceiling lights, etc.)
_NAV_HEIGHT = 1.6

# Structural elements to always exclude (not furniture obstacles)
_STRUCTURAL_NAMES = re.compile(
    r"^(floor|wall|door|doorsill|ceiling|window|curtain)",
    re.IGNORECASE,
)

# Max z_bottom for an object to be considered a floor-level obstacle.
# Objects sitting ON furniture (z_bottom > threshold) are skipped.
_FLOOR_Z_THRESHOLD = 0.15

# Minimum XY footprint area (m²) to be considered an obstacle.
# Skips tiny items that don't meaningfully block walking.
_MIN_OBSTACLE_AREA = 0.05

# Room types to EXCLUDE from walkable area
_OUTDOOR_TYPES: set[str] = {"balcony", "terrace", "unknown", "outdoor", "exterior"}


# ── Data types ───────────────────────────────────────────────────────────────

class Footprint(NamedTuple):
    """Axis-aligned bounding box of an object's XY footprint."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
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


def _shrink_polygon(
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


# Wall margin: shrink room polygons by this amount for walkability
# (keeps camera away from walls). Room_id uses original unshrunk polygons.
_WALL_MARGIN = 0.25


def _rotated_aabb(
    cx: float, cy: float, hx: float, hy: float, angle: float,
) -> Footprint:
    """Compute axis-aligned bounding box of a rotated rectangle.

    Args:
        cx, cy: Center position.
        hx, hy: Half-extents (half-width, half-height).
        angle: Rotation angle in radians (CCW).

    Returns:
        Footprint with world-space AABB.
    """
    cos_a = abs(math.cos(angle))
    sin_a = abs(math.sin(angle))
    # Half-extents of rotated AABB
    rx = hx * cos_a + hy * sin_a
    ry = hx * sin_a + hy * cos_a
    return Footprint(cx - rx, cx + rx, cy - ry, cy + ry)


def _quat_to_yaw(w: float, x: float, y: float, z: float) -> float:
    """Extract yaw (rotation around Z axis) from quaternion (w, x, y, z)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _point_in_footprint(px: float, py: float, fp: Footprint) -> bool:
    """Check if point (px, py) is inside a footprint AABB."""
    return fp.x_min <= px <= fp.x_max and fp.y_min <= py <= fp.y_max


# ── Polygon extraction per dataset ──────────────────────────────────────────

def _extract_polygons_interioragent(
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
        if filter_outdoor and any(t in room_type for t in _OUTDOOR_TYPES):
            continue
        poly = room.get("polygon", [])
        if len(poly) >= 3:
            polygons.append(poly)
    return polygons


def _extract_polygons_internscenes(scene_dir: Path) -> list[list[list[float]]]:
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


def _extract_polygons_scenesmith(scene_dir: Path) -> list[list[list[float]]]:
    """Extract room polygons from SDF collision boxes + YAML frame offsets."""
    geom_dir = scene_dir / "room_geometry"
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not geom_dir.exists() or not yaml_path.exists():
        return []

    # Parse YAML for room frame translations
    frame_offsets: dict[str, tuple[float, float]] = {}
    with open(yaml_path) as f:
        yaml_text = f.read()
    for m in re.finditer(
        r"name:\s+room_(\w+)_frame\s*\n"
        r"(?:\s+.*\n){0,5}?"
        r"\s+translation:\s*\[([^\]]+)\]",
        yaml_text,
    ):
        room_name = m.group(1)
        coords = [float(x.strip()) for x in m.group(2).split(",")]
        frame_offsets[room_name] = (coords[0], coords[1])

    polygons: list[list[list[float]]] = []
    for sdf_path in sorted(geom_dir.glob("room_geometry_*.sdf")):
        room_name = sdf_path.stem.replace("room_geometry_", "")
        if room_name not in frame_offsets:
            print(f"  [WARN] no frame offset for room '{room_name}', skipping")
            continue
        tx, ty = frame_offsets[room_name]

        try:
            tree = ET.parse(sdf_path)
            root = tree.getroot()
        except ET.ParseError:
            continue

        floor_size = None
        for collision in root.iter("collision"):
            if "floor" in collision.get("name", "").lower():
                box = collision.find(".//box/size")
                if box is not None and box.text:
                    parts = box.text.strip().split()
                    if len(parts) >= 2:
                        floor_size = (float(parts[0]), float(parts[1]))
                break

        if floor_size is None:
            continue

        dx, dy = floor_size
        hx, hy = dx / 2, dy / 2
        polygon = [
            [tx - hx, ty - hy],
            [tx + hx, ty - hy],
            [tx + hx, ty + hy],
            [tx - hx, ty + hy],
        ]
        polygons.append(polygon)

    return polygons


# ── Obstacle (furniture) extraction per dataset ─────────────────────────────

def _extract_obstacles_internscenes(scene_dir: Path) -> list[Footprint]:
    """Extract ground-level object footprints from ``layout.json``.

    bbox format: [cx, cy, cz, sx, sy, sz, rz, rx, ry]
    sx/sy/sz are half-extents.
    """
    layout_path = scene_dir / "layout.json"
    if not layout_path.exists():
        return []
    with open(layout_path) as f:
        objects = json.load(f)

    footprints: list[Footprint] = []
    for obj in objects:
        bbox = obj.get("bbox")
        if not bbox or len(bbox) < 7:
            continue
        cx, cy, cz = bbox[0], bbox[1], bbox[2]
        sx, sy, sz = bbox[3], bbox[4], bbox[5]
        rz = bbox[6]

        # Skip objects not on the floor
        z_bottom = cz - sz
        if z_bottom > _FLOOR_Z_THRESHOLD:
            continue

        # Skip non-obstacle categories
        category = obj.get("category", "").lower()
        if category in ("light", "window", "door", "picture", "mirror", "carpet"):
            continue

        # Skip tiny items
        if sx * sy * 4 < _MIN_OBSTACLE_AREA:
            continue

        footprints.append(_rotated_aabb(cx, cy, sx, sy, rz))

    return footprints


def _extract_obstacles_scenesmith(scene_dir: Path) -> list[Footprint]:
    """Extract furniture footprints from ``house.dmd.yaml`` + SDF files.

    Parses add_model entries for furniture positions (room-local coords)
    and corresponding SDF files for collision box sizes.
    """
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not yaml_path.exists():
        return []

    with open(yaml_path) as f:
        yaml_text = f.read()

    # Parse room frame offsets
    frame_offsets: dict[str, tuple[float, float]] = {}
    for m in re.finditer(
        r"name:\s+room_(\w+)_frame\s*\n"
        r"(?:\s+.*\n){0,5}?"
        r"\s+translation:\s*\[([^\]]+)\]",
        yaml_text,
    ):
        room_name = m.group(1)
        coords = [float(x.strip()) for x in m.group(2).split(",")]
        frame_offsets[room_name] = (coords[0], coords[1])

    # Parse furniture add_model entries
    # Pattern: name, file (SDF path), translation, rotation, base_frame
    footprints: list[Footprint] = []
    model_pattern = re.compile(
        r"- add_model:\s*\n"
        r"\s+name:\s+(\S+)\s*\n"
        r"\s+file:\s+(\S+)\s*\n"
        r"(?:.*?\n)*?"
        r"\s+translation:\s*\[([^\]]+)\]\s*\n"
        r"(?:.*?\n)*?"
        r"\s+(?:angle_deg:\s*([\d.e+-]+))?"
        r"(?:.*?\n)*?"
        r"\s+base_frame:\s+room_(\w+)_frame",
        re.MULTILINE,
    )

    for m in model_pattern.finditer(yaml_text):
        name = m.group(1)
        sdf_rel = m.group(2)
        coords = [float(x.strip()) for x in m.group(3).split(",")]
        angle_deg = float(m.group(4)) if m.group(4) else 0.0
        room_name = m.group(5)

        # Skip non-furniture (room geometry models, etc.)
        if "room_geometry" in name:
            continue
        if _STRUCTURAL_NAMES.match(name):
            continue

        if room_name not in frame_offsets:
            continue

        # World position = room offset + local translation
        tx, ty = frame_offsets[room_name]
        wx = tx + coords[0]
        wy = ty + coords[1]

        # Try to get size from SDF file
        sdf_path_str = sdf_rel.replace("package://scene/", "")
        sdf_path = scene_dir / sdf_path_str
        if not sdf_path.exists():
            # Try finding the SDF by name
            sdf_candidates = list(scene_dir.rglob(f"{name.split('_')[0]}*.sdf"))
            if sdf_candidates:
                sdf_path = sdf_candidates[0]
            else:
                # Use a default small footprint
                footprints.append(Footprint(wx - 0.3, wx + 0.3, wy - 0.3, wy + 0.3))
                continue

        # Parse SDF for collision box size
        try:
            tree = ET.parse(sdf_path)
            root = tree.getroot()
        except ET.ParseError:
            footprints.append(Footprint(wx - 0.3, wx + 0.3, wy - 0.3, wy + 0.3))
            continue

        # Find any collision box (not just floor)
        box_size = None
        for box_elem in root.iter("box"):
            size_elem = box_elem.find("size")
            if size_elem is not None and size_elem.text:
                parts = size_elem.text.strip().split()
                if len(parts) >= 2:
                    box_size = (float(parts[0]), float(parts[1]))
                    break

        if box_size:
            hx, hy = box_size[0] / 2, box_size[1] / 2
            angle_rad = math.radians(angle_deg)
            footprints.append(_rotated_aabb(wx, wy, hx, hy, angle_rad))
        else:
            footprints.append(Footprint(wx - 0.3, wx + 0.3, wy - 0.3, wy + 0.3))

    return footprints


def _extract_obstacles_interioragent(scene_dir: Path) -> list[Footprint]:
    """Extract object footprints from USDA scene + pxr mesh bbox.

    1. Parse USDA text to extract all Xform transforms.
    2. Use pxr to load each mesh USD and get intrinsic bounding box.
    3. Compute world XY footprint from translate + orient + scale + intrinsic bbox.
    """
    # Find the USDA file
    usda_files = list(scene_dir.glob("*.usda"))
    if not usda_files:
        print(f"  [WARN] No USDA file found in {scene_dir}")
        return []
    usda_path = usda_files[0]

    # Parse USDA text for Xform entries with mesh references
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

    # Try to load pxr for mesh bbox extraction
    try:
        from pxr import Usd, UsdGeom  # noqa: F401
        has_pxr = True
    except ImportError:
        has_pxr = False
        print("  [WARN] pxr not available — skipping mesh bbox extraction for InteriorAgent")
        print("         Run with IsaacSim Python for full furniture detection.")

    # Cache mesh bboxes to avoid reloading
    mesh_bbox_cache: dict[str, tuple[float, float, float, float, float, float] | None] = {}

    footprints: list[Footprint] = []
    for name, mesh_file, orient, scale, translate in objects:
        # Skip structural elements (floor, wall, door, ceiling, etc.)
        if _STRUCTURAL_NAMES.match(name):
            continue

        tx, ty, tz = translate
        w, qx, qy, qz = orient
        sx, sy, sz = scale

        # Get mesh intrinsic bbox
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
            continue  # Can't determine size, skip

        # Intrinsic bbox in mesh local space
        bb_min_x, bb_min_y, bb_min_z, bb_max_x, bb_max_y, bb_max_z = mesh_bb

        # Z-bottom in world space
        z_bottom = tz + bb_min_z * abs(sz)

        # Skip objects not on the floor (sitting on furniture, wall-mounted, etc.)
        if z_bottom > _FLOOR_Z_THRESHOLD:
            continue

        # Scaled half-extents
        hx = (bb_max_x - bb_min_x) / 2 * abs(sx)
        hy = (bb_max_y - bb_min_y) / 2 * abs(sy)

        # Skip tiny items
        if hx * hy * 4 < _MIN_OBSTACLE_AREA:
            continue

        # Yaw from quaternion
        yaw = _quat_to_yaw(w, qx, qy, qz)

        footprints.append(_rotated_aabb(tx, ty, hx, hy, yaw))

    print(f"  {len(footprints)} furniture footprints extracted ({len(objects)} objects total)")
    return footprints


# ── Door bridge extraction (InteriorAgent) ───────────────────────────────────

def _extract_doors_interioragent(scene_dir: Path) -> list[tuple[float, float]]:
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


def _extract_doors_scenesmith(scene_dir: Path) -> list[tuple[float, float]]:
    """Extract door positions from SDF wall collision gaps.

    Doors are gaps (>0.5m) between consecutive wall collision segments
    on the same wall in room_geometry SDF files.
    """
    geom_dir = scene_dir / "room_geometry"
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not geom_dir.exists() or not yaml_path.exists():
        return []

    # Parse room frame offsets
    with open(yaml_path) as f:
        yaml_text = f.read()
    frame_offsets: dict[str, tuple[float, float]] = {}
    for m in re.finditer(
        r"name:\s+room_(\w+)_frame\s*\n(?:\s+.*\n){0,5}?\s+translation:\s*\[([^\]]+)\]",
        yaml_text,
    ):
        room_name = m.group(1)
        coords = [float(x.strip()) for x in m.group(2).split(",")]
        frame_offsets[room_name] = (coords[0], coords[1])

    doors: list[tuple[float, float]] = []

    for sdf_path in sorted(geom_dir.glob("room_geometry_*.sdf")):
        room_name = sdf_path.stem.replace("room_geometry_", "")
        if room_name not in frame_offsets:
            continue
        tx, ty = frame_offsets[room_name]

        try:
            tree = ET.parse(sdf_path)
            root = tree.getroot()
        except ET.ParseError:
            continue

        # Group wall collision segments by wall direction
        # wall name format: {dir}_wall_collision or {dir}_wall_collision_{N}
        wall_segments: dict[str, list[tuple[float, float, float, float]]] = {}
        for collision in root.iter("collision"):
            name = collision.get("name", "")
            if "wall" not in name.lower():
                continue

            box = collision.find(".//box/size")
            pose_elem = collision.find(".//pose")
            if box is None or box.text is None:
                continue

            parts = box.text.strip().split()
            sx, sy = float(parts[0]), float(parts[1])
            px, py = 0.0, 0.0
            if pose_elem is not None and pose_elem.text:
                pose_vals = pose_elem.text.strip().split()
                px, py = float(pose_vals[0]), float(pose_vals[1])

            # Determine wall direction from name
            wall_dir = name.split("_wall")[0]  # north, south, east, west
            wall_segments.setdefault(wall_dir, []).append((px, py, sx, sy))

        # Find gaps in each wall direction
        for wall_dir, segments in wall_segments.items():
            if len(segments) < 2:
                continue

            is_horizontal = wall_dir in ("north", "south")

            if is_horizontal:
                # Segments along x-axis. Sort by x position.
                segments.sort(key=lambda s: s[0])
                wall_y = segments[0][1]  # all segments share same y
                for i in range(len(segments) - 1):
                    px1, _, sx1, _ = segments[i]
                    px2, _, sx2, _ = segments[i + 1]
                    end1 = px1 + sx1 / 2
                    start2 = px2 - sx2 / 2
                    gap = start2 - end1
                    if gap > 0.5:
                        gap_cx = (end1 + start2) / 2
                        doors.append((tx + gap_cx, ty + wall_y))
            else:
                # Segments along y-axis. Sort by y position.
                segments.sort(key=lambda s: s[1])
                wall_x = segments[0][0]  # all segments share same x
                for i in range(len(segments) - 1):
                    _, py1, _, sy1 = segments[i]
                    _, py2, _, sy2 = segments[i + 1]
                    end1 = py1 + sy1 / 2
                    start2 = py2 - sy2 / 2
                    gap = start2 - end1
                    if gap > 0.5:
                        gap_cy = (end1 + start2) / 2
                        doors.append((tx + wall_x, ty + gap_cy))

    # Deduplicate nearby doors (same door detected from both sides)
    unique: list[tuple[float, float]] = []
    for dx, dy in doors:
        if not any(abs(dx - ux) < 0.3 and abs(dy - uy) < 0.3 for ux, uy in unique):
            unique.append((dx, dy))

    return unique


# ── Core computation ────────────────────────────────────────────────────────

def compute_walkable_grid(
    polygons: list[list[list[float]]],
    step: float = 0.5,
    obstacles: list[Footprint] | None = None,
    door_positions: list[tuple[float, float]] | None = None,
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
]:
    """Compute walkable cells, room IDs, and adjacency.

    Args:
        polygons: List of room polygons (each a list of [x, y] vertices).
        step: Grid cell size in metres.
        obstacles: Object footprints to exclude from walkable cells.
        door_positions: Door XY positions for bridge cells (InteriorAgent).

    Returns:
        Tuple of:
        - cells: List of (ix, iy) walkable cell indices.
        - room_ids: Dict mapping (ix, iy) → list of room polygon indices.
        - adjacency: Dict mapping (ix, iy) → [east, north, west, south] (0/1).
    """
    if not polygons:
        return [], {}, {}

    # Shrink polygons for walkability (keep camera away from walls)
    shrunk_polys = [_shrink_polygon(poly, _WALL_MARGIN) for poly in polygons]
    shrunk_polys = [p for p in shrunk_polys if len(p) >= 3]

    # Compute grid bounds from original polygon extents
    all_x = [p[0] for poly in polygons for p in poly]
    all_y = [p[1] for poly in polygons for p in poly]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)

    ix_min = math.floor(xmin / step) - 1
    ix_max = math.ceil(xmax / step) + 1
    iy_min = math.floor(ymin / step) - 1
    iy_max = math.ceil(ymax / step) + 1

    # Step 1: Determine walkability (shrunk polygons) and room membership (original)
    cell_rooms: dict[tuple[int, int], list[int]] = {}
    for ix in range(ix_min, ix_max + 1):
        for iy in range(iy_min, iy_max + 1):
            wx = ix * step
            wy = iy * step
            # Check walkability using shrunk polygons
            in_shrunk = any(_point_in_polygon(wx, wy, sp) for sp in shrunk_polys)
            if not in_shrunk:
                continue
            # Assign room_id using original polygons
            rooms: list[int] = []
            for ri, poly in enumerate(polygons):
                if _point_in_polygon(wx, wy, poly):
                    rooms.append(ri)
            if not rooms:
                # Inside shrunk but not original (rare edge case) — skip
                continue
            cell_rooms[(ix, iy)] = rooms

    # Step 2: Remove cells blocked by furniture obstacles
    if obstacles:
        blocked = set()
        for ix, iy in cell_rooms:
            wx = ix * step
            wy = iy * step
            for fp in obstacles:
                if _point_in_footprint(wx, wy, fp):
                    blocked.add((ix, iy))
                    break
        for cell in blocked:
            del cell_rooms[cell]

    # Step 3: Add door bridge cells (InteriorAgent)
    if door_positions:
        for dx, dy in door_positions:
            # Find nearest grid cell to door position
            dix = round(dx / step)
            diy = round(dy / step)

            if (dix, diy) in cell_rooms:
                continue  # Already walkable

            # Find adjacent rooms to assign room_ids to bridge cell
            bridge_rooms: set[int] = set()
            for ddx, ddy in [(1, 0), (-1, 0), (0, 1), (0, -1),
                             (2, 0), (-2, 0), (0, 2), (0, -2)]:
                neighbor = (dix + ddx, diy + ddy)
                if neighbor in cell_rooms:
                    bridge_rooms.update(cell_rooms[neighbor])

            if bridge_rooms:
                cell_rooms[(dix, diy)] = sorted(bridge_rooms)

    # Step 4: Build cell list and room_ids dict
    cells = sorted(cell_rooms.keys())
    room_ids = cell_rooms
    walkable_set = set(cells)

    # Step 5: Compute adjacency (east=+x, north=+y, west=-x, south=-y)
    dx_dirs = [1, 0, -1, 0]
    dy_dirs = [0, 1, 0, -1]

    adjacency: dict[tuple[int, int], list[int]] = {}
    for ix, iy in cells:
        my_rooms = set(room_ids[(ix, iy)])
        adj = [0, 0, 0, 0]
        for d in range(4):
            nix = ix + dx_dirs[d]
            niy = iy + dy_dirs[d]
            if (nix, niy) in walkable_set:
                neighbor_rooms = set(room_ids[(nix, niy)])
                if my_rooms & neighbor_rooms:  # Share at least one room
                    adj[d] = 1
        adjacency[(ix, iy)] = adj

    # Step 6: Compute connected components via BFS on adjacency
    components = _compute_components(cells, adjacency)

    return cells, room_ids, adjacency, components


def _compute_components(
    cells: list[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """Find connected components using adjacency. Returns list of components
    (each a list of indices into ``cells``), sorted by size descending."""
    dx_dirs = [1, 0, -1, 0]
    dy_dirs = [0, 1, 0, -1]
    cell_set = set(cells)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    visited: set[tuple[int, int]] = set()
    components: list[list[int]] = []

    for cell in cells:
        if cell in visited:
            continue
        comp: list[int] = []
        queue = deque([cell])
        while queue:
            c = queue.popleft()
            if c in visited:
                continue
            visited.add(c)
            comp.append(cell_to_idx[c])
            adj = adjacency.get(c, [0, 0, 0, 0])
            for d in range(4):
                if adj[d]:
                    n = (c[0] + dx_dirs[d], c[1] + dy_dirs[d])
                    if n in cell_set and n not in visited:
                        queue.append(n)
        components.append(comp)

    components.sort(key=len, reverse=True)
    return components


def visible_cells(
    ix: int, iy: int, yaw_idx: int,
    walkable: set[tuple[int, int]],
    fov_deg: float = 90.0,
    num_rays: int = 60,
    max_range: int = 30,
    skip_near: int = 1,
) -> set[tuple[int, int]]:
    """2D ray casting visibility from (ix, iy) facing yaw_idx.

    Args:
        skip_near: Skip first N cells per ray (near-blind zone).
    """
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    center = yaw_angles[yaw_idx]
    half_fov = math.radians(fov_deg / 2)

    vis: set[tuple[int, int]] = set()
    for i in range(num_rays):
        angle = center - half_fov + (2 * half_fov * i / (num_rays - 1))
        dx = math.cos(angle)
        dy = math.sin(angle)
        for step in range(1, max_range):
            cix = round(ix + dx * step)
            ciy = round(iy + dy * step)
            if (cix, ciy) not in walkable:
                break
            if step > skip_near:
                vis.add((cix, ciy))
    return vis


def weighted_visible_cells(
    ix: int, iy: int, yaw_idx: int,
    walkable: set[tuple[int, int]],
    fov_deg: float = 90.0,
    num_rays: int = 60,
    max_range: int = 30,
    skip_near: int = 1,
) -> dict[tuple[int, int], float]:
    """Like ``visible_cells`` but returns distance-weighted visibility.

    Weight = 1/distance (closer = higher weight).
    """
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    center = yaw_angles[yaw_idx]
    half_fov = math.radians(fov_deg / 2)

    vis: dict[tuple[int, int], float] = {}
    for i in range(num_rays):
        angle = center - half_fov + (2 * half_fov * i / (num_rays - 1))
        dx = math.cos(angle)
        dy = math.sin(angle)
        for step in range(1, max_range):
            cix = round(ix + dx * step)
            ciy = round(iy + dy * step)
            if (cix, ciy) not in walkable:
                break
            if step > skip_near:
                w = 1.0 / step
                if (cix, ciy) not in vis or vis[(cix, ciy)] < w:
                    vis[(cix, ciy)] = w
    return vis


def compute_fov_difficulty(
    path_states: list[tuple[int, int, int]],
    goal_ix: int, goal_iy: int, goal_yaw: int,
    walkable: set[tuple[int, int]],
) -> dict:
    """Compute FOV-based difficulty metrics along a BFS path.

    Returns dict with: init_overlap, step_overlaps, first_overlap_step,
    first_overlap_ratio, overlap_auc, path_length, num_turns.
    """
    if not path_states:
        return {
            "init_overlap": 0.0, "step_overlaps": [],
            "first_overlap_step": 0, "first_overlap_ratio": 0.0,
            "overlap_auc": 0.0, "path_length": 0, "num_turns": 0,
        }

    W_goal = weighted_visible_cells(goal_ix, goal_iy, goal_yaw, walkable)
    w_goal_total = sum(W_goal.values()) if W_goal else 1.0

    cumulative_fov: dict[tuple[int, int], float] = {}
    step_overlaps: list[float] = []
    first_overlap_step = len(path_states)
    found_first = False

    for step_i, (six, siy, syaw) in enumerate(path_states):
        W_step = weighted_visible_cells(six, siy, syaw, walkable)
        for cell, w in W_step.items():
            cumulative_fov[cell] = max(cumulative_fov.get(cell, 0), w)
        overlap = sum(
            min(cumulative_fov.get(c, 0), w) for c, w in W_goal.items()
        ) / max(w_goal_total, 1e-6)
        step_overlaps.append(overlap)
        if not found_first and overlap > 0:
            first_overlap_step = step_i
            found_first = True

    if not found_first:
        first_overlap_step = len(path_states)

    n = len(step_overlaps)
    path_len = max(len(path_states) - 1, 1)

    # Uniform AUC
    overlap_auc = sum(step_overlaps) / max(n, 1)

    # Exponential-decay weighted AUC (γ=0.8): earlier steps matter more
    gamma = 0.8
    weights = [gamma ** i for i in range(n)]
    w_total = sum(weights) if weights else 1.0
    weighted_auc = sum(o * w for o, w in zip(step_overlaps, weights)) / max(w_total, 1e-6)

    return {
        "init_overlap": step_overlaps[0] if step_overlaps else 0.0,
        "step_overlaps": step_overlaps,
        "first_overlap_step": first_overlap_step,
        "first_overlap_ratio": first_overlap_step / path_len,
        "overlap_auc": overlap_auc,
        "weighted_auc": weighted_auc,
        "path_length": path_len,
        "num_turns": sum(
            1 for i in range(1, len(path_states))
            if path_states[i][2] != path_states[i - 1][2]
        ),
    }


# ── I/O ─────────────────────────────────────────────────────────────────────

def write_walkable_cells(
    out_path: Path,
    cells: list[tuple[int, int]],
    step: float,
    room_ids: dict[tuple[int, int], list[int]],
    adjacency: dict[tuple[int, int], list[int]],
    components: list[list[int]] | None = None,
) -> None:
    """Write walkable_cells.json."""
    data: dict = {
        "step": step,
        "cells": [[ix, iy] for ix, iy in cells],
        "room_ids": {
            f"{ix},{iy}": rids
            for (ix, iy), rids in room_ids.items()
        },
        "adjacency": {
            f"{ix},{iy}": adj
            for (ix, iy), adj in adjacency.items()
        },
    }
    if components is not None:
        data["components"] = components
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def load_walkable_cells(
    walkable_json: Path,
) -> tuple[
    float,
    set[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    list[list[int]],
]:
    """Load walkable_cells.json.

    Returns:
        Tuple of (step, cells_set, room_ids_dict, adjacency_dict, components).
        For legacy files without optional fields, returns empty dicts/lists.
    """
    with open(walkable_json) as f:
        data = json.load(f)

    step_val: float = data["step"]
    cells_list: list[tuple[int, int]] = [(c[0], c[1]) for c in data["cells"]]
    cells: set[tuple[int, int]] = set(cells_list)

    room_ids: dict[tuple[int, int], list[int]] = {}
    if "room_ids" in data:
        for key, rids in data["room_ids"].items():
            ix, iy = key.split(",")
            room_ids[(int(ix), int(iy))] = rids

    adjacency: dict[tuple[int, int], list[int]] = {}
    if "adjacency" in data:
        for key, adj in data["adjacency"].items():
            ix, iy = key.split(",")
            adjacency[(int(ix), int(iy))] = adj

    components: list[list[int]] = data.get("components", [])

    return step_val, cells, room_ids, adjacency, components


# ── Scene processing ────────────────────────────────────────────────────────

_POLYGON_EXTRACTORS: dict[str, callable] = {
    "interioragent": lambda d: _extract_polygons_interioragent(d),
    "internscenes-gen": lambda d: _extract_polygons_internscenes(d),
    "scenesmith": lambda d: _extract_polygons_scenesmith(d),
}

_OBSTACLE_EXTRACTORS: dict[str, callable] = {
    "interioragent": lambda d: _extract_obstacles_interioragent(d),
    "internscenes-gen": lambda d: _extract_obstacles_internscenes(d),
    "scenesmith": lambda d: _extract_obstacles_scenesmith(d),
}


def process_scene(
    scene_dir: Path,
    step: float,
    dataset_type: str = "interioragent",
) -> int:
    """Generate walkable_cells.json for one scene directory.

    Returns:
        Number of walkable cells generated, or -1 if no room data found.
    """
    poly_extractor = _POLYGON_EXTRACTORS.get(dataset_type)
    obs_extractor = _OBSTACLE_EXTRACTORS.get(dataset_type)
    if poly_extractor is None:
        print(f"  [ERROR] Unknown dataset type: {dataset_type}")
        return -1

    polygons = poly_extractor(scene_dir)
    if not polygons:
        print(f"  [skip] no room data in {scene_dir} (type={dataset_type})")
        return -1

    print(f"  {scene_dir.name}: {len(polygons)} room polygon(s)")

    # Extract obstacles
    obstacles = obs_extractor(scene_dir) if obs_extractor else []
    if obstacles:
        print(f"  {scene_dir.name}: {len(obstacles)} obstacle footprints")

    # Extract doors (InteriorAgent and SceneSmith)
    doors = None
    if dataset_type == "interioragent":
        doors = _extract_doors_interioragent(scene_dir)
    elif dataset_type == "scenesmith":
        doors = _extract_doors_scenesmith(scene_dir)
    if doors:
        print(f"  {scene_dir.name}: {len(doors)} doors")

    # Compute walkable grid
    cells, room_ids, adjacency, components = compute_walkable_grid(
        polygons, step, obstacles, doors,
    )

    comp_sizes = [len(c) for c in components]
    out_path = scene_dir / "walkable_cells.json"
    write_walkable_cells(out_path, cells, step, room_ids, adjacency, components)
    print(
        f"  {scene_dir.name}: {len(cells)} walkable cells, "
        f"{len(components)} component(s) {comp_sizes} → {out_path.name}"
    )
    return len(cells)


def _find_scene_dirs(dataset_dir: Path, dataset_type: str) -> list[Path]:
    """Find scene directories under a dataset root."""
    if dataset_type == "interioragent":
        return sorted({p.parent for p in dataset_dir.rglob("rooms.json")})
    elif dataset_type == "internscenes-gen":
        return sorted({
            p.parent.parent
            for p in dataset_dir.rglob("StructureMesh/boundary_points.json")
        })
    elif dataset_type == "scenesmith":
        return sorted({
            p.parent for p in dataset_dir.rglob("room_geometry")
            if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists()
        })
    return []


# ── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate walkable_cells.json for navigation scenes.",
    )
    parser.add_argument(
        "--scene-dir", type=Path, default=None,
        help="Process a single scene directory.",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=None,
        help="Process all scenes under this dataset root.",
    )
    parser.add_argument(
        "--step", type=float, default=0.5,
        help="Grid cell size in metres (default: 0.5).",
    )
    parser.add_argument(
        "--dataset-type", type=str, default="interioragent",
        choices=list(_POLYGON_EXTRACTORS.keys()),
        help="Dataset type for polygon extraction.",
    )
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    if args.scene_dir:
        process_scene(args.scene_dir.resolve(), args.step, args.dataset_type)
    else:
        dataset_dir = args.dataset_dir.resolve()
        scene_dirs = _find_scene_dirs(dataset_dir, args.dataset_type)
        if not scene_dirs:
            print(f"No scenes found under {dataset_dir} (type={args.dataset_type})")
            return
        total = 0
        for sd in scene_dirs:
            n = process_scene(sd, args.step, args.dataset_type)
            if n > 0:
                total += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total} total walkable cells.")


if __name__ == "__main__":
    main()
