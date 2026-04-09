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
from collections import Counter, deque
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


class Obstacle(NamedTuple):
    """Axis-aligned bounding box of an object's XY footprint with height."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_top: float  # top of obstacle in world frame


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
_WALL_MARGIN = 0.1

# Obstacle margin: expand furniture AABB by this amount for walkability
# (keeps camera away from furniture edges).
_OBSTACLE_MARGIN = 0.15


def _rotated_aabb(
    cx: float, cy: float, hx: float, hy: float, angle: float,
    z_top: float | None = None,
) -> Footprint | Obstacle:
    """Compute axis-aligned bounding box of a rotated rectangle.

    Args:
        cx, cy: Center position.
        hx, hy: Half-extents (half-width, half-height).
        angle: Rotation angle in radians (CCW).
        z_top: If provided, return Obstacle with height; otherwise Footprint.

    Returns:
        Footprint or Obstacle with world-space AABB.
    """
    cos_a = abs(math.cos(angle))
    sin_a = abs(math.sin(angle))
    # Half-extents of rotated AABB
    rx = hx * cos_a + hy * sin_a
    ry = hx * sin_a + hy * cos_a
    if z_top is not None:
        return Obstacle(cx - rx, cx + rx, cy - ry, cy + ry, z_top)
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

def _extract_obstacles_internscenes(scene_dir: Path) -> list[Obstacle]:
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

        z_top = cz + sz  # center + half-height = top of object
        obstacles.append(_rotated_aabb(cx, cy, sx, sy, rz, z_top=z_top))

    return obstacles


def _bbox_from_collision_objs(sdf_dir: Path) -> tuple[float, float, float] | None:
    """Read XYZ bounding box from collision OBJ vertices in *_coacd directories.

    Scans all *_coacd/ subdirectories for .obj files and computes the
    combined bounding box. OBJ convention: X/Y horizontal, Z vertical.
    Returns (size_x, size_y, max_z) or None.
    """
    all_x: list[float] = []
    all_y: list[float] = []
    all_z: list[float] = []
    for coacd_dir in sdf_dir.glob("*_coacd"):
        for obj_path in coacd_dir.glob("*.obj"):
            try:
                with open(obj_path) as f:
                    for line in f:
                        if line.startswith("v "):
                            parts = line.split()
                            if len(parts) >= 4:
                                all_x.append(float(parts[1]))
                                all_y.append(float(parts[2]))
                                all_z.append(float(parts[3]))
            except (OSError, ValueError):
                continue
    if all_x and all_y:
        dx = max(all_x) - min(all_x)
        dy = max(all_y) - min(all_y)
        max_z = max(all_z) if all_z else 1.0
        if dx > 0.05 and dy > 0.05:
            return (dx, dy, max_z)
    return None


def _bbox_from_gltf(gltf_path: Path) -> tuple[float, float, float] | None:
    """Read XYZ bounding box from GLTF accessor min/max.

    GLTF uses Y-up convention: accessor X = scene X, accessor Z = scene Y,
    accessor Y = scene Z (height).
    Returns (size_x, size_y, max_z) in scene coordinates, or None if not found.
    """
    try:
        with open(gltf_path) as f:
            data = json.load(f)
        for acc in data.get("accessors", []):
            if "max" in acc and "min" in acc and len(acc["max"]) >= 3:
                dx = acc["max"][0] - acc["min"][0]
                dy = acc["max"][2] - acc["min"][2]  # GLTF Z → scene Y
                max_z = acc["max"][1]  # GLTF Y → scene Z (height)
                if dx > 0.05 and dy > 0.05:
                    return (dx, dy, max_z)
    except (json.JSONDecodeError, OSError):
        pass
    return None


# SceneSmith items to skip (not floor-level obstacles)
_SCENESMITH_SKIP = re.compile(
    r"("
    # Ceiling-mounted
    r"ceiling_fan|recessed_downlight|recessed_light|flush_mount|"
    r"linear_ceiling_light|pendant_light|track_lighting|track_light|"
    r"semi_flush_light|cylinder_downlight|exhaust_fan_grille|"
    # Wall-mounted
    r"sconce|wall_sconce|smoke_detector|smoke_co_detector|"
    r"hook_rail|towel_bar|key_shelf|"
    r"mirror|print|painting|art_print|canvas_print|canvas_artwork|"
    r"photograph|photography_print|wall_print|wall_planter|"
    r"sketch_print|line_art_print|clock|"
    # Floor-level walkable
    r"rug|runner_rug|bath_rug|carpet|mat"
    r")",
    re.IGNORECASE,
)


def _extract_obstacles_scenesmith(scene_dir: Path) -> list[Obstacle]:
    """Extract furniture footprints with height from ``house.dmd.yaml`` + SDF/GLTF files.

    Handles two YAML patterns:
    1. ``add_model`` with inline pose + ``base_frame`` (floor furniture)
    2. Compact ``add_model`` + separate ``add_weld`` (wall/ceiling items)

    Reads bounding box from SDF ``<box>`` elements or GLTF accessor min/max.
    """
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not yaml_path.exists():
        return []

    with open(yaml_path) as f:
        yaml_text = f.read()

    # ── Parse room frame offsets ──────────────────────────────────────────────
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

    # ── Collect all models: name → sdf_path ──────────────────────────────────
    model_files: dict[str, str] = {}  # name → SDF relative path

    # Pattern 1: inline add_model (multi-line with base_frame)
    inline_pattern = re.compile(
        r"- add_model:\s*\n"
        r"\s+name:\s+(\S+)\s*\n"
        r"\s+file:\s+(\S+)",
        re.MULTILINE,
    )
    for m in inline_pattern.finditer(yaml_text):
        model_files[m.group(1)] = m.group(2)

    # Pattern 2: compact add_model (single-line with braces)
    compact_pattern = re.compile(
        r"- add_model:\s*\{name:\s*(\S+),\s*file:\s*'([^']+)'\}",
    )
    for m in compact_pattern.finditer(yaml_text):
        model_files[m.group(1)] = m.group(2)

    # ── Collect poses: name → (room_name, translation, angle_deg, axis) ──────
    # Each model gets its pose from either inline base_frame or add_weld.
    ModelPose = tuple[str, list[float], float, list[float]]  # room, trans, angle, axis
    model_poses: dict[str, ModelPose] = {}

    # Source 1: inline pose with base_frame
    # Flexible: body name can be base_link, E_body_N, etc.
    # Fields (translation, rotation, base_frame) can appear in any order.
    pose_pattern = re.compile(
        r"- add_model:\s*\n"
        r"\s+name:\s+(\S+)\s*\n"
        r"\s+file:\s+\S+\s*\n"
        r"\s+default_free_body_pose:\s*\n"
        r"\s+\S+:\s*\n"  # any body name (base_link, E_body_4, etc.)
        r"((?:\s+.*\n)+?)"  # capture the body block
        r"(?=\s*-\s|\Z)",  # until next list item or end
        re.MULTILINE,
    )
    for m in pose_pattern.finditer(yaml_text):
        name = m.group(1)
        block = m.group(2)
        # Extract fields from the body block
        t_m = re.search(r"translation:\s*\[([^\]]+)\]", block)
        a_m = re.search(r"angle_deg:\s*([\d.e+-]+)", block)
        ax_m = re.search(r"axis:\s*\[([^\]]+)\]", block)
        r_m = re.search(r"base_frame:\s+room_(\w+)_frame", block)
        if t_m and a_m and ax_m and r_m:
            trans = [float(x.strip()) for x in t_m.group(1).split(",")]
            angle = float(a_m.group(1))
            axis = [float(x.strip()) for x in ax_m.group(1).split(",")]
            room = r_m.group(1)
            model_poses[name] = (room, trans, angle, axis)

    # Source 2: add_weld (for compact add_model entries)
    weld_pattern = re.compile(
        r"- add_weld:\s*\n"
        r"\s+parent:\s+room_(\w+)_frame\s*\n"
        r"\s+child:\s+(\S+)::base_link\s*\n"
        r"\s+X_PC:\s*\n"
        r"\s+translation:\s*\[([^\]]+)\]\s*\n"
        r"\s+rotation:\s+!AngleAxis\s*\n"
        r"\s+angle_deg:\s*([\d.e+-]+)\s*\n"
        r"\s+axis:\s*\[([^\]]+)\]",
        re.MULTILINE,
    )
    for m in weld_pattern.finditer(yaml_text):
        room = m.group(1)
        name = m.group(2)
        trans = [float(x.strip()) for x in m.group(3).split(",")]
        angle = float(m.group(4))
        axis = [float(x.strip()) for x in m.group(5).split(",")]
        model_poses[name] = (room, trans, angle, axis)

    # ── Build obstacles with height ────────────────────────────────────────
    obstacles: list[Obstacle] = []
    n_total = 0
    n_skip = 0
    n_ok = 0

    for name, sdf_rel in model_files.items():
        # Skip room geometry
        if "room_geometry" in name or name in ("house_frame",):
            continue
        if _STRUCTURAL_NAMES.match(name):
            continue
        # Skip frames (room_*_frame)
        if name.endswith("_frame"):
            continue

        n_total += 1

        # Skip non-obstacle items (ceiling lights, wall art, rugs, etc.)
        # Strip room prefix (e.g. "bedroom_ceiling_fan_0" → "ceiling_fan_0")
        name_no_room = re.sub(r"^[a-z_]+?_(?=[a-z])", "", name, count=1)
        if _SCENESMITH_SKIP.search(name_no_room):
            n_skip += 1
            continue

        # Must have a pose
        if name not in model_poses:
            continue
        room, trans, angle_deg, axis = model_poses[name]

        if room not in frame_offsets:
            continue

        # World position = room offset + local translation
        tx, ty = frame_offsets[room]
        wx = tx + trans[0]
        wy = ty + trans[1]
        wz = trans[2] if len(trans) > 2 else 0.0

        # Axis-angle → Z-rotation projection
        z_angle_deg = angle_deg * axis[2] if axis else 0.0
        angle_rad = math.radians(z_angle_deg)

        # ── Get size from SDF/GLTF ───────────────────────────────────────
        sdf_path_str = sdf_rel.replace("package://scene/", "")
        sdf_path = scene_dir / sdf_path_str
        size_xy: tuple[float, float] | None = None
        z_height: float | None = None  # height of the object

        if sdf_path.exists():
            try:
                tree = ET.parse(sdf_path)
                sdf_root = tree.getroot()

                scale_factor = 1.0
                for mesh_elem in sdf_root.iter("mesh"):
                    scale_elem = mesh_elem.find("scale")
                    if scale_elem is not None and scale_elem.text:
                        s_parts = scale_elem.text.strip().split()
                        if s_parts:
                            scale_factor = float(s_parts[0])
                        break

                # Try 1: <box> collision element (room geometry, simple furniture)
                for box_elem in sdf_root.iter("box"):
                    size_elem = box_elem.find("size")
                    if size_elem is not None and size_elem.text:
                        parts = size_elem.text.strip().split()
                        if len(parts) >= 2:
                            size_xy = (float(parts[0]), float(parts[1]))
                            if len(parts) >= 3:
                                z_height = float(parts[2])
                            break

                # Try 2: collision OBJ bounding box (*_coacd directories)
                if size_xy is None:
                    bbox = _bbox_from_collision_objs(sdf_path.parent)
                    if bbox:
                        size_xy = (bbox[0] * scale_factor,
                                   bbox[1] * scale_factor)
                        z_height = bbox[2] * scale_factor  # max_z from OBJ

                # Try 3: GLTF visual mesh bounding box (fallback)
                if size_xy is None:
                    for mesh_elem in sdf_root.iter("mesh"):
                        uri_elem = mesh_elem.find("uri")
                        if uri_elem is not None and uri_elem.text:
                            uri = uri_elem.text.strip()
                            if uri.endswith(".gltf"):
                                gltf_path = sdf_path.parent / uri
                                bbox = _bbox_from_gltf(gltf_path)
                                if bbox:
                                    size_xy = (bbox[0] * scale_factor,
                                               bbox[1] * scale_factor)
                                    z_height = bbox[2] * scale_factor
                                    break

            except ET.ParseError:
                pass

        # Compute z_top in world frame
        z_top = wz + (z_height if z_height is not None else 1.0)

        if size_xy:
            hx, hy = size_xy[0] / 2, size_xy[1] / 2
            obstacles.append(_rotated_aabb(wx, wy, hx, hy, angle_rad, z_top=z_top))
        else:
            # Fallback: 1.0×1.0m, 1.0m height
            obstacles.append(Obstacle(wx - 0.5, wx + 0.5, wy - 0.5, wy + 0.5, z_top))

        n_ok += 1

    print(f"  [SceneSmith] {n_total} furniture items: {n_ok} with footprint, "
          f"{n_skip} skipped (lights/wall/rug), "
          f"{n_total - n_ok - n_skip} no pose/room")

    return obstacles


def _extract_obstacles_interioragent(scene_dir: Path) -> list[Obstacle]:
    """Extract object footprints with height from USDA scene + pxr mesh bbox.

    1. Parse USDA text to extract all Xform transforms.
    2. Use pxr to load each mesh USD and get intrinsic bounding box.
    3. Compute world XY footprint + z_top from translate + orient + scale + intrinsic bbox.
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

    obstacles: list[Obstacle] = []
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

        # Z-top in world space
        z_top = tz + bb_max_z * abs(sz)

        # Scaled half-extents
        hx = (bb_max_x - bb_min_x) / 2 * abs(sx)
        hy = (bb_max_y - bb_min_y) / 2 * abs(sy)

        # Skip tiny items
        if hx * hy * 4 < _MIN_OBSTACLE_AREA:
            continue

        # Yaw from quaternion
        yaw = _quat_to_yaw(w, qx, qy, qz)

        obstacles.append(_rotated_aabb(tx, ty, hx, hy, yaw, z_top=z_top))

    print(f"  {len(obstacles)} furniture obstacles extracted ({len(objects)} objects total)")
    return obstacles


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
    obstacles: list[Obstacle] | list[Footprint] | None = None,
    door_positions: list[tuple[float, float]] | None = None,
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    list[list[int]],
    dict[tuple[int, int], float],
    list[tuple[int, int]],
]:
    """Compute walkable cells, room IDs, adjacency, height map, and room cells.

    Args:
        polygons: List of room polygons (each a list of [x, y] vertices).
        step: Grid cell size in metres.
        obstacles: Object footprints (Obstacle with height or Footprint) to
            exclude from walkable cells.
        door_positions: Door XY positions for bridge cells (InteriorAgent).

    Returns:
        Tuple of:
        - cells: List of (ix, iy) walkable cell indices.
        - room_ids: Dict mapping (ix, iy) → list of room polygon indices.
        - adjacency: Dict mapping (ix, iy) → [east, north, west, south] (0/1).
        - components: Connected components (list of index lists).
        - height_map: Dict mapping (ix, iy) → max obstacle z_top for cells
          with obstacles. Only cells with obstacles are included.
        - room_cells: List of all (ix, iy) cells inside room polygons
          (superset of walkable cells — includes furniture-occupied cells).
    """
    if not polygons:
        return [], {}, {}, [], {}, []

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

    # Save room_cells_pre (before obstacle removal, before door bridges)
    # Will be updated after door bridges are added.
    room_cells_pre = set(cell_rooms.keys())

    # Step 2: Build height_map and remove cells blocked by furniture obstacles
    # Expand obstacle AABB by _OBSTACLE_MARGIN to keep camera away from edges.
    height_map: dict[tuple[int, int], float] = {}
    if obstacles:
        blocked = set()
        m = _OBSTACLE_MARGIN
        for ix, iy in cell_rooms:
            wx = ix * step
            wy = iy * step
            for obs in obstacles:
                # Check against expanded AABB
                if (obs.x_min - m <= wx <= obs.x_max + m
                        and obs.y_min - m <= wy <= obs.y_max + m):
                    blocked.add((ix, iy))
                    z_top = obs.z_top if isinstance(obs, Obstacle) else _NAV_HEIGHT
                    if (ix, iy) not in height_map or z_top > height_map[(ix, iy)]:
                        height_map[(ix, iy)] = z_top
        for cell in blocked:
            del cell_rooms[cell]

    # Step 3: Add door bridge cells
    # Room polygons have wall-thickness gaps (~0.24m) between them.
    # Add a small line of cells at each interior door to bridge the gap.
    if door_positions:
        dx_dirs = [1, 0, -1, 0]
        dy_dirs = [0, 1, 0, -1]

        for dx, dy in door_positions:
            dix = round(dx / step)
            diy = round(dy / step)

            # Find 2 rooms this door connects
            room_counts = Counter()
            for ddx in range(-3, 4):
                for ddy in range(-3, 4):
                    nb = (dix + ddx, diy + ddy)
                    if nb in cell_rooms:
                        for r in cell_rooms[nb]:
                            room_counts[r] += 1
            door_rooms = sorted([r for r, _ in room_counts.most_common(2)])
            if len(door_rooms) < 2:
                continue  # exterior door

            # Add a small cross (±1) around door position
            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    cell = (dix + ddx, diy + ddy)
                    if cell in cell_rooms:
                        continue
                    # Must have at least one walkable neighbor
                    has_neighbor = any(
                        (cell[0] + dx_dirs[d], cell[1] + dy_dirs[d]) in cell_rooms
                        for d in range(4)
                    )
                    if has_neighbor:
                        cell_rooms[cell] = door_rooms

    # Finalize room_cells: union of pre-obstacle polygon cells and post-door-bridge walkable cells.
    # Includes: walkable cells + furniture-blocked cells + door bridge cells.
    # Used by 3D FOV to determine room boundaries (ray stops when leaving room_cells).
    all_room_cells = sorted(room_cells_pre | set(cell_rooms.keys()))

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

    return cells, room_ids, adjacency, components, height_map, all_room_cells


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


def weighted_visible_cells(
    ix: int, iy: int, yaw_idx: int,
    walkable: set[tuple[int, int]],
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    h_rays: int = 30,
    v_rays: int = 30,
    max_range: int = 30,
    skip_near: int = 1,
    grid_step: float = 0.25,
) -> dict[tuple[int, int], float]:
    """3D ray casting visibility from (ix, iy) facing yaw_idx.

    Casts h_rays × v_rays rays within the camera FOV cone. Each ray
    checks for intersection with obstacle volumes (using height_map)
    and room boundaries (using room_cells). Returns distance-weighted
    visibility per ground cell.

    If room_cells/height_map are not provided, falls back to 2D
    walkable-set-based ray casting.

    Weight = (fraction of rays reaching cell) / distance.
    """
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    center = yaw_angles[yaw_idx]
    half_h_fov = math.radians(h_fov_deg / 2)

    # 2D legacy mode (no height data)
    if room_cells is None or height_map is None:
        vis: dict[tuple[int, int], float] = {}
        for i in range(h_rays):
            angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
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

    # ── 3D ray casting mode ──────────────────────────────────────────────
    half_v_fov = math.radians(v_fov_deg / 2)
    cam_z = camera_height

    # Build vertical angle array
    v_angles: list[float] = []
    for j in range(v_rays):
        v_angles.append(-half_v_fov + (2 * half_v_fov * j / max(v_rays - 1, 1)))

    # Per-cell: count how many rays reach it
    ray_counts: dict[tuple[int, int], int] = {}
    ray_dists: dict[tuple[int, int], float] = {}  # closest distance

    for i in range(h_rays):
        h_angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
        cos_h = math.cos(h_angle)
        sin_h = math.sin(h_angle)

        for j, v_angle in enumerate(v_angles):
            cos_v = math.cos(v_angle)
            sin_v = math.sin(v_angle)

            # Ray direction in 3D
            rdx = cos_h * cos_v
            rdy = sin_h * cos_v
            rdz = sin_v

            # Step along ray
            for step in range(1, max_range):
                # World position along ray (in grid units for XY)
                rx = ix + rdx * step
                ry = iy + rdy * step
                rz = cam_z + rdz * step * grid_step  # convert to metres

                cix = round(rx)
                ciy = round(ry)
                cell = (cix, ciy)

                # Hit ground
                if rz <= 0:
                    if step > skip_near and cell in room_cells:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                # Outside room boundary → wall
                if cell not in room_cells:
                    break

                # Hit obstacle (ray z is within obstacle volume)
                obs_h = height_map.get(cell, 0.0)
                if obs_h > 0 and rz <= obs_h:
                    # Ray hits obstacle — mark the cell as visible
                    if step > skip_near:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                # Ray passes through — mark this room cell as visible
                if step > skip_near:
                    ray_counts[cell] = ray_counts.get(cell, 0) + 1
                    d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                    if cell not in ray_dists or d < ray_dists[cell]:
                        ray_dists[cell] = d

    # Convert ray counts to weights: (ray_fraction) / distance
    vis: dict[tuple[int, int], float] = {}
    total_rays = h_rays * v_rays
    for cell, count in ray_counts.items():
        d = ray_dists.get(cell, 1.0)
        vis[cell] = (count / total_rays) / max(d, 1.0)

    return vis


def compute_fov_difficulty(
    path_states: list[tuple[int, int, int]],
    goal_ix: int, goal_iy: int, goal_yaw: int,
    walkable: set[tuple[int, int]],
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    grid_step: float = 0.25,
) -> dict:
    """Compute FOV-based difficulty metrics along a BFS path.

    When room_cells and height_map are provided, uses 3D ray casting.
    Otherwise falls back to 2D walkable-set visibility.

    Returns dict with: coverage/relevance curves, AUC, difficulty_score,
    path_length, num_turns.
    """
    if not path_states:
        return {
            "init_overlap": 0.0, "coverage_curve": [], "relevance_curve": [],
            "first_overlap_step": 0, "first_overlap_ratio": 0.0,
            "coverage_auc": 0.0, "weighted_coverage_auc": 0.0,
            "relevance_auc": 0.0, "weighted_relevance_auc": 0.0,
            "difficulty_score": 0.0, "path_length": 0, "num_turns": 0,
        }

    fov_kw: dict = dict(
        room_cells=room_cells, height_map=height_map,
        camera_height=camera_height, h_fov_deg=h_fov_deg,
        v_fov_deg=v_fov_deg, grid_step=grid_step,
    )
    W_goal = weighted_visible_cells(goal_ix, goal_iy, goal_yaw, walkable, **fov_kw)
    w_goal_total = sum(W_goal.values()) if W_goal else 1.0

    cumulative_fov: dict[tuple[int, int], float] = {}
    coverage_curve: list[float] = []   # goal coverage (cumulative)
    relevance_curve: list[float] = []  # per-step relevance
    first_overlap_step = len(path_states)
    found_first = False

    for step_i, (six, siy, syaw) in enumerate(path_states):
        W_step = weighted_visible_cells(six, siy, syaw, walkable, **fov_kw)

        # Cumulative FOV union
        for cell, w in W_step.items():
            cumulative_fov[cell] = max(cumulative_fov.get(cell, 0), w)

        # Coverage: how much of goal's view has been seen so far
        cov = sum(
            min(cumulative_fov.get(c, 0), w) for c, w in W_goal.items()
        ) / max(w_goal_total, 1e-6)
        coverage_curve.append(cov)

        # Relevance: of what I currently see, how much is goal-related
        w_step_total = sum(W_step.values()) if W_step else 0.0
        if w_step_total > 1e-6:
            rel = sum(
                min(W_step.get(c, 0), w) for c, w in W_goal.items()
            ) / w_step_total
        else:
            rel = 0.0
        relevance_curve.append(rel)

        if not found_first and cov > 0:
            first_overlap_step = step_i
            found_first = True

    if not found_first:
        first_overlap_step = len(path_states)

    n = len(coverage_curve)
    path_len = max(len(path_states) - 1, 1)
    alpha = 0.5
    weights = [alpha ** (i / max(n - 1, 1)) for i in range(n)]
    w_total = sum(weights) if weights else 1.0

    # Coverage AUC (uniform + weighted)
    coverage_auc = sum(coverage_curve) / max(n, 1)
    weighted_coverage_auc = sum(
        o * w for o, w in zip(coverage_curve, weights)
    ) / max(w_total, 1e-6)

    # Relevance AUC (uniform + weighted)
    relevance_auc = sum(relevance_curve) / max(n, 1)
    weighted_relevance_auc = sum(
        o * w for o, w in zip(relevance_curve, weights)
    ) / max(w_total, 1e-6)

    # Difficulty score: D = L × (1 - Acov) × (1 - Arel)
    difficulty_score = path_len * (1 - weighted_coverage_auc) * (1 - weighted_relevance_auc)

    return {
        "init_overlap": coverage_curve[0] if coverage_curve else 0.0,
        "coverage_curve": coverage_curve,
        "relevance_curve": relevance_curve,
        "first_overlap_step": first_overlap_step,
        "first_overlap_ratio": first_overlap_step / path_len,
        "coverage_auc": coverage_auc,
        "weighted_coverage_auc": weighted_coverage_auc,
        "relevance_auc": relevance_auc,
        "weighted_relevance_auc": weighted_relevance_auc,
        "difficulty_score": difficulty_score,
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
    height_map: dict[tuple[int, int], float] | None = None,
    room_cells: list[tuple[int, int]] | None = None,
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
    if height_map:
        data["height_map"] = {
            f"{ix},{iy}": round(z, 3)
            for (ix, iy), z in height_map.items()
        }
    if room_cells is not None:
        data["room_cells"] = [[ix, iy] for ix, iy in room_cells]
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def load_walkable_cells(
    walkable_json: Path,
) -> tuple[
    float,
    list[tuple[int, int]],
    set[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    list[list[int]],
    dict[tuple[int, int], float],
    set[tuple[int, int]],
]:
    """Load walkable_cells.json.

    Returns:
        Tuple of (step, cells_list, cells_set, room_ids, adjacency, components,
        height_map, room_cells_set).
        cells_list preserves JSON order (needed for component indices).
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

    height_map: dict[tuple[int, int], float] = {}
    if "height_map" in data:
        for key, z in data["height_map"].items():
            ix, iy = key.split(",")
            height_map[(int(ix), int(iy))] = float(z)

    room_cells_set: set[tuple[int, int]] = set()
    if "room_cells" in data:
        room_cells_set = {(c[0], c[1]) for c in data["room_cells"]}
    else:
        # Backward compat: use walkable cells as room cells
        room_cells_set = cells.copy()

    return step_val, cells_list, cells, room_ids, adjacency, components, height_map, room_cells_set


# ── Scene processing ────────────────────────────────────────────────────────

_POLYGON_EXTRACTORS: dict = {
    "interioragent": lambda d: _extract_polygons_interioragent(d),
    "internscenes-gen": lambda d: _extract_polygons_internscenes(d),
    "scenesmith": lambda d: _extract_polygons_scenesmith(d),
}

_OBSTACLE_EXTRACTORS: dict = {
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
    cells, room_ids, adjacency, components, height_map, room_cells = \
        compute_walkable_grid(polygons, step, obstacles, doors)

    comp_sizes = [len(c) for c in components]
    out_path = scene_dir / "walkable_cells.json"
    write_walkable_cells(
        out_path, cells, step, room_ids, adjacency, components,
        height_map=height_map, room_cells=room_cells,
    )
    n_heights = len(height_map)
    print(
        f"  {scene_dir.name}: {len(cells)} walkable cells, "
        f"{len(room_cells)} room cells, {n_heights} cells with height, "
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
        "--step", type=float, default=0.25,
        help="Grid cell size in metres (default: 0.25).",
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
