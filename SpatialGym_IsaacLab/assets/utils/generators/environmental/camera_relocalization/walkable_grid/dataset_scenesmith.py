"""SceneSmith dataset — polygon, obstacle, and door extraction."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .geometry import (
    STRUCTURAL_NAMES,
    Obstacle,
    rotated_aabb,
)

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


def _parse_frame_offsets(yaml_text: str) -> dict[str, tuple[float, float]]:
    """Parse room frame translations from house.dmd.yaml."""
    offsets: dict[str, tuple[float, float]] = {}
    for m in re.finditer(
        r"name:\s+room_(\w+)_frame\s*\n"
        r"(?:\s+.*\n){0,5}?"
        r"\s+translation:\s*\[([^\]]+)\]",
        yaml_text,
    ):
        room_name = m.group(1)
        coords = [float(x.strip()) for x in m.group(2).split(",")]
        offsets[room_name] = (coords[0], coords[1])
    return offsets


def extract_polygons(scene_dir: Path) -> list[list[list[float]]]:
    """Extract room polygons from SDF collision boxes + YAML frame offsets."""
    geom_dir = scene_dir / "room_geometry"
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not geom_dir.exists() or not yaml_path.exists():
        return []

    with open(yaml_path) as f:
        yaml_text = f.read()
    frame_offsets = _parse_frame_offsets(yaml_text)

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


def _bbox_from_collision_objs(sdf_dir: Path) -> tuple[float, float, float] | None:
    """Read XYZ bounding box from collision OBJ vertices in *_coacd directories.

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
    Returns (size_x, size_y, max_z) in scene coordinates, or None.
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


def extract_obstacles(scene_dir: Path) -> list[Obstacle]:
    """Extract furniture footprints with height from ``house.dmd.yaml`` + SDF/GLTF files."""
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not yaml_path.exists():
        return []

    with open(yaml_path) as f:
        yaml_text = f.read()

    frame_offsets = _parse_frame_offsets(yaml_text)

    # -- Collect all models: name -> sdf_path --
    model_files: dict[str, str] = {}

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

    # -- Collect poses: name -> (room_name, translation, angle_deg, axis) --
    ModelPose = tuple[str, list[float], float, list[float]]
    model_poses: dict[str, ModelPose] = {}

    # Source 1: inline pose with base_frame
    pose_pattern = re.compile(
        r"- add_model:\s*\n"
        r"\s+name:\s+(\S+)\s*\n"
        r"\s+file:\s+\S+\s*\n"
        r"\s+default_free_body_pose:\s*\n"
        r"\s+\S+:\s*\n"  # any body name
        r"((?:\s+.*\n)+?)"  # capture the body block
        r"(?=\s*-\s|\Z)",
        re.MULTILINE,
    )
    for m in pose_pattern.finditer(yaml_text):
        name = m.group(1)
        block = m.group(2)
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

    # -- Build obstacles with height --
    obstacles: list[Obstacle] = []
    n_total = 0
    n_skip = 0
    n_ok = 0

    for name, sdf_rel in model_files.items():
        if "room_geometry" in name or name in ("house_frame",):
            continue
        if STRUCTURAL_NAMES.match(name):
            continue
        if name.endswith("_frame"):
            continue

        n_total += 1

        # Skip non-obstacle items
        name_no_room = re.sub(r"^[a-z_]+?_(?=[a-z])", "", name, count=1)
        if _SCENESMITH_SKIP.search(name_no_room):
            n_skip += 1
            continue

        if name not in model_poses:
            continue
        room, trans, angle_deg, axis = model_poses[name]

        if room not in frame_offsets:
            continue

        tx, ty = frame_offsets[room]
        wx = tx + trans[0]
        wy = ty + trans[1]
        wz = trans[2] if len(trans) > 2 else 0.0

        z_angle_deg = angle_deg * axis[2] if axis else 0.0
        angle_rad = math.radians(z_angle_deg)

        # -- Get size from SDF/GLTF --
        sdf_path_str = sdf_rel.replace("package://scene/", "")
        sdf_path = scene_dir / sdf_path_str
        size_xy: tuple[float, float] | None = None
        z_height: float | None = None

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

                # Try 1: <box> collision element
                for box_elem in sdf_root.iter("box"):
                    size_elem = box_elem.find("size")
                    if size_elem is not None and size_elem.text:
                        parts = size_elem.text.strip().split()
                        if len(parts) >= 2:
                            size_xy = (float(parts[0]), float(parts[1]))
                            if len(parts) >= 3:
                                z_height = float(parts[2])
                            break

                # Try 2: collision OBJ bounding box
                if size_xy is None:
                    bbox = _bbox_from_collision_objs(sdf_path.parent)
                    if bbox:
                        size_xy = (bbox[0] * scale_factor,
                                   bbox[1] * scale_factor)
                        z_height = bbox[2] * scale_factor

                # Try 3: GLTF visual mesh bounding box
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

        z_top = wz + (z_height if z_height is not None else 1.0)

        if size_xy:
            hx, hy = size_xy[0] / 2, size_xy[1] / 2
            obstacles.append(rotated_aabb(wx, wy, hx, hy, angle_rad, z_top=z_top))
        else:
            obstacles.append(Obstacle(wx - 0.5, wx + 0.5, wy - 0.5, wy + 0.5, z_top))

        n_ok += 1

    print(f"  [SceneSmith] {n_total} furniture items: {n_ok} with footprint, "
          f"{n_skip} skipped (lights/wall/rug), "
          f"{n_total - n_ok - n_skip} no pose/room")

    return obstacles


def extract_doors(scene_dir: Path) -> list[tuple[float, float]]:
    """Extract door positions from SDF wall collision gaps."""
    geom_dir = scene_dir / "room_geometry"
    yaml_path = scene_dir / "combined_house" / "house.dmd.yaml"
    if not geom_dir.exists() or not yaml_path.exists():
        return []

    with open(yaml_path) as f:
        yaml_text = f.read()
    frame_offsets = _parse_frame_offsets(yaml_text)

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

            wall_dir = name.split("_wall")[0]
            wall_segments.setdefault(wall_dir, []).append((px, py, sx, sy))

        # Find gaps in each wall direction
        for wall_dir, segments in wall_segments.items():
            if len(segments) < 2:
                continue

            is_horizontal = wall_dir in ("north", "south")

            if is_horizontal:
                segments.sort(key=lambda s: s[0])
                wall_y = segments[0][1]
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
                segments.sort(key=lambda s: s[1])
                wall_x = segments[0][0]
                for i in range(len(segments) - 1):
                    _, py1, _, sy1 = segments[i]
                    _, py2, _, sy2 = segments[i + 1]
                    end1 = py1 + sy1 / 2
                    start2 = py2 - sy2 / 2
                    gap = start2 - end1
                    if gap > 0.5:
                        gap_cy = (end1 + start2) / 2
                        doors.append((tx + wall_x, ty + gap_cy))

    # Deduplicate nearby doors
    unique: list[tuple[float, float]] = []
    for dx, dy in doors:
        if not any(abs(dx - ux) < 0.3 and abs(dy - uy) < 0.3 for ux, uy in unique):
            unique.append((dx, dy))

    return unique
