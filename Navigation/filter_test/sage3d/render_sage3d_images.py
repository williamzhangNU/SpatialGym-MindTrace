#!/usr/bin/env python3
"""
Render a single view per SAGE-3D scene in Isaac Sim.

- No extra lighting (scene USD has its own)
- Single image: camera from inside corner (~40% from edge toward center), height 2m, looking at center
- Uses omni.isaac.sensor.Camera + cam.get_rgba()

Run with Isaac Sim 5.0+:
    ~/isaacsim/python.sh filter_test/sage3d/render_sage3d_images.py \\
        --scene-id 01/0023_840016 --headless

Output:
    visualization/sage3d/render/01/0023_840016.jpg
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from isaacsim import SimulationApp
from PIL import Image

parser = argparse.ArgumentParser(description="Render top + corner for one SAGE-3D scene.")
parser.add_argument(
    "--scene-id",
    type=str,
    required=True,
    help="e.g. '01/0023_840016' (category/scene_folder).",
)
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/SAGE-3D",
    help="Root for SAGE-3D.",
)
parser.add_argument(
    "--output-root",
    type=str,
    default="/home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/sage3d/render",
    help="Output root: <output_root>/01/0023_840016.jpg etc.",
)
parser.add_argument("--width", type=int, default=1024)
parser.add_argument("--height", type=int, default=768)
parser.add_argument("--headless", action="store_true")
parser.add_argument(
    "--metadata",
    type=str,
    default="/home/user/jingwen/SpatialGym/Navigation/filter_test/scene_lists/sage-3d/sampled_100_with_metadata.json",
    help="JSON with largest_room_bbox_xy (used when available, proven to match USD for many scenes).",
)
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.usd  # noqa: E402
from omni.isaac.core import World  # noqa: E402
from omni.isaac.core.utils.stage import open_stage  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402

# Camera: try official SAGE-3D / Isaac Sim 5.0+ path first
try:
    from omni.isaac.sensor import Camera  # noqa: E402
except ImportError:
    try:
        from isaacsim.sensors.camera import Camera  # noqa: E402
    except ImportError:
        raise ImportError("Need omni.isaac.sensor.Camera or isaacsim.sensors.camera.Camera (Isaac Sim 5.0+)")

# Official SAGE-3D settings from generate_images.py
CAMERA_RESOLUTION = (1024, 768)
CAMERA_FOCAL_LENGTH = 8.0
WORLD_STEP_COUNT = 8
RENDER_STEP_COUNT = 8  # 3DGS needs more frames to resolve


def load_room_from_metadata(metadata_path: Path, scene_name: str) -> tuple:
    """Load largest_room_centroid_xy and bbox from metadata. Returns (cx, cy, x_min, y_min, x_max, y_max) or (None,)*6."""
    if not metadata_path.is_file():
        return (None,) * 6
    try:
        with open(metadata_path) as f:
            entries = json.load(f)
        for e in entries:
            if e.get("scene_id") != scene_name:
                continue
            centroid = e.get("largest_room_centroid_xy")
            bbox = e.get("largest_room_bbox_xy")
            if centroid and len(centroid) >= 2 and bbox and len(bbox) >= 4:
                return (
                    float(centroid[0]),
                    float(centroid[1]),
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                )
            return (None,) * 6
        return (None,) * 6
    except Exception:
        return (None,) * 6


def _polygon_area(pts: List[List[float]]) -> float:
    """Shoelace formula for polygon area (can be negative for winding)."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) * 0.5


def load_room_from_structure(scene_dir: Path) -> tuple:
    """
    Load largest room bbox and wall height from structure.json.
    Returns (x_min, y_min, x_max, y_max, wall_height) or (None,)*5.
    structure.json has rooms[].profile (polygon) and walls[].height in USD coords.
    """
    path = scene_dir / "structure.json"
    if not path.is_file():
        return (None,) * 5
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return (None,) * 5
    rooms = data.get("rooms")
    walls = data.get("walls")
    if not rooms or not walls:
        return (None,) * 5
    wall_height = float(walls[0].get("height", 2.8))
    best_room = None
    best_area = -1.0
    for r in rooms:
        profile = r.get("profile")
        if not profile or len(profile) < 3:
            continue
        area = _polygon_area(profile)
        if area > best_area:
            best_area = area
            best_room = profile
    if not best_room:
        return (None,) * 5
    xs = [p[0] for p in best_room]
    ys = [p[1] for p in best_room]
    return (min(xs), min(ys), max(xs), max(ys), wall_height)


def load_wall_height_from_structure(scene_dir: Path) -> float:
    """Get wall height from structure.json. Returns 2.8 if not found."""
    path = scene_dir / "structure.json"
    if not path.is_file():
        return 2.8
    try:
        with open(path) as f:
            data = json.load(f)
        walls = data.get("walls")
        if walls and len(walls) > 0:
            return float(walls[0].get("height", 2.8))
    except Exception:
        pass
    return 2.8


def load_camera_from_usd(usd_path: Path) -> tuple:
    """
    Parse USD customLayerData cameraSettings.Perspective for position and target.
    Returns (position, target) as ([x,y,z], [x,y,z]) or (None, None).
    """
    try:
        text = usd_path.read_text()
    except Exception:
        return (None, None)
    persp = re.search(
        r"dictionary Perspective = \{[^}]*double3 position = \(([^)]+)\)[^}]*double3 target = \(([^)]+)\)",
        text,
        re.DOTALL,
    )
    if not persp:
        return (None, None)
    try:
        pos = [float(x.strip()) for x in persp.group(1).split(",")]
        tgt = [float(x.strip()) for x in persp.group(2).split(",")]
        if len(pos) >= 3 and len(tgt) >= 3:
            return (pos[:3], tgt[:3])
    except (ValueError, IndexError):
        pass
    return (None, None)


def load_bounds_from_occupancy(scene_dir: Path) -> tuple:
    """Read occupancy.json min/max/center. Returns (bounds_min, bounds_max, center) or (None, None, None)."""
    occ_path = scene_dir / "occupancy.json"
    if not occ_path.exists():
        return (None, None, None)
    with open(occ_path) as f:
        data = json.load(f)
    bounds_min = data.get("min")
    bounds_max = data.get("max")
    center = data.get("center")
    if not bounds_min or not bounds_max or len(bounds_min) < 3 or len(bounds_max) < 3:
        return (None, None, None)
    if bounds_min[0] > bounds_max[0] or bounds_min[1] > bounds_max[1] or bounds_min[2] > bounds_max[2]:
        return (None, None, None)
    return (bounds_min, bounds_max, center if center and len(center) >= 2 else None)


def _set_camera_look_at(stage, cam_prim_path: str, position: List[float], target: List[float]) -> None:
    """
    Set camera pose using Gf.Matrix4d().SetLookAt (Tutorials/randomization_snippets.md).
    Avoids roll issues from hand-coded quaternion.
    """
    eye = Gf.Vec3d(*position)
    target_vec = Gf.Vec3d(*target)
    up_axis = Gf.Vec3d(0, 0, 1)
    look_at_quat = (
        Gf.Matrix4d().SetLookAt(eye, target_vec, up_axis).GetInverse().ExtractRotation().GetQuat()
    )
    prim = stage.GetPrimAtPath(cam_prim_path)
    xform = UsdGeom.Xformable(prim)
    if not prim.HasAttribute("xformOp:translate"):
        xform.AddTranslateOp()
    if not prim.HasAttribute("xformOp:orient"):
        xform.AddOrientOp()
    prim.GetAttribute("xformOp:translate").Set(eye)
    prim.GetAttribute("xformOp:orient").Set(look_at_quat)  # Gf.Quatd from Matrix4d


CAMERA_HEIGHT_EYE = 1.8  # meters
OFFSET_FROM_CENTER = 1.5  # fixed distance (m) from center toward corner
MARGIN = 0.4  # min distance from bbox edge
TARGET_BELOW = 0.4  # target z below camera (look slightly down)


def make_pose_from_center_and_bbox(
    cx: float,
    cy: float,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    wall_height: float,
) -> Dict[str, Any]:
    """
    Camera = center + fixed offset outward. Target = center. z ≈ 1.8m.
    """
    corner_x, corner_y = x_max, y_max
    dx = corner_x - cx
    dy = corner_y - cy
    dist = (dx * dx + dy * dy) ** 0.5
    if dist > 1e-6:
        scale = min(OFFSET_FROM_CENTER, dist * 0.6) / dist
    else:
        scale = 0.0
    pos_x = cx + dx * scale
    pos_y = cy + dy * scale
    pos_x = max(x_min + MARGIN, min(x_max - MARGIN, pos_x))
    pos_y = max(y_min + MARGIN, min(y_max - MARGIN, pos_y))

    cam_z = min(wall_height - 0.4, CAMERA_HEIGHT_EYE)
    cam_z = max(1.0, cam_z)
    position = [pos_x, pos_y, cam_z]
    target = [cx, cy, cam_z - TARGET_BELOW]
    return {"position": position, "target": target, "up": [0.0, 0.0, 1.0]}


def make_pose_from_room_bbox(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    wall_height: float,
) -> Dict[str, Any]:
    """Fallback: use bbox center when no metadata centroid."""
    cx = (x_min + x_max) * 0.5
    cy = (y_min + y_max) * 0.5
    return make_pose_from_center_and_bbox(cx, cy, x_min, y_min, x_max, y_max, wall_height)


def make_pose_from_occupancy(bounds_min: List[float], bounds_max: List[float]) -> Dict[str, Any]:
    """Fallback: camera at center+offset, target at center."""
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    x_min, y_min = bounds_min[0], bounds_min[1]
    x_max, y_max = bounds_max[0], bounds_max[1]
    corner_x, corner_y = x_max, y_max
    dx, dy = corner_x - cx, corner_y - cy
    dist = (dx * dx + dy * dy) ** 0.5
    if dist > 1e-6:
        scale = min(OFFSET_FROM_CENTER, dist * 0.6) / dist
    else:
        scale = 0.0
    pos_x = max(x_min + MARGIN, min(x_max - MARGIN, cx + dx * scale))
    pos_y = max(y_min + MARGIN, min(y_max - MARGIN, cy + dy * scale))
    cam_z = CAMERA_HEIGHT_EYE
    position = [pos_x, pos_y, cam_z]
    target = [cx, cy, cam_z - TARGET_BELOW]
    return {"position": position, "target": target, "up": [0.0, 0.0, 1.0]}


def main() -> None:
    scene_id = args.scene_id
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()
    resolution = (args.width, args.height)

    try:
        cat, scene_name = scene_id.split("/", 1)
    except ValueError:
        raise ValueError(f"scene-id must be 'XX/scene_folder' (e.g. 01/0023_840016), got: {scene_id}")

    scene_dir = data_root / cat / scene_name
    usd_id = scene_name.split("_")[-1]
    usd_path = scene_dir / f"{usd_id}.usda"

    if not usd_path.exists():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    # Try USD built-in camera first (cameraSettings.Perspective)
    usd_pos, usd_tgt = load_camera_from_usd(usd_path)
    use_usd_camera = usd_pos is not None and usd_tgt is not None

    if not use_usd_camera:
        meta = load_room_from_metadata(Path(args.metadata), scene_name)
        if meta[0] is not None:
            cx, cy, x_min, y_min, x_max, y_max = meta
            wall_h = load_wall_height_from_structure(scene_dir)
            cam_spec = make_pose_from_center_and_bbox(cx, cy, x_min, y_min, x_max, y_max, wall_h)
        else:
            room_data = load_room_from_structure(scene_dir)
            x_min, y_min, x_max, y_max, wall_h = room_data
            if x_min is not None and wall_h is not None:
                cam_spec = make_pose_from_room_bbox(x_min, y_min, x_max, y_max, wall_h)
            else:
                bounds_min, bounds_max, _ = load_bounds_from_occupancy(scene_dir)
                if bounds_min is None or bounds_max is None:
                    raise RuntimeError(f"No metadata, structure.json or occupancy.json in {scene_dir}")
                cam_spec = make_pose_from_occupancy(bounds_min, bounds_max)

    out_cat = output_root / cat
    out_cat.mkdir(parents=True, exist_ok=True)

    print(f"[sage3d] Scene: {scene_id}, USD: {usd_path}")

    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open stage: {usd_path}")

    stage = omni.usd.get_context().get_stage()
    # Minimal EnvLight required for 3DGS headless capture (scene DomeLight 700 is too dim)
    if not stage.GetPrimAtPath("/World/EnvLight"):
        dome = UsdLux.DomeLight.Define(stage, "/World/EnvLight")
        dome.CreateIntensityAttr(30000.0)
        dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    # Initialize World (official SAGE-3D pipeline)
    world = World()
    world.reset()
    for _ in range(WORLD_STEP_COUNT):
        world.step(render=True)

    # Create Camera sensor (official API - NOT Replicator)
    sensor_cam_path = "/World/Sage3dRenderCamera"
    cam = Camera(prim_path=sensor_cam_path, frequency=30, resolution=resolution)
    cam.initialize()

    cam_prim = stage.GetPrimAtPath(sensor_cam_path)
    usd_cam = UsdGeom.Camera(cam_prim)
    usd_cam.GetFocalLengthAttr().Set(CAMERA_FOCAL_LENGTH)

    out_path = out_cat / f"{scene_name}.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if use_usd_camera:
        _set_camera_look_at(stage, sensor_cam_path, usd_pos, usd_tgt)
        print(f"[sage3d] Using USD Perspective camera")
    else:
        _set_camera_look_at(stage, sensor_cam_path, cam_spec["position"], cam_spec["target"])

    for _ in range(RENDER_STEP_COUNT):
        world.step(render=True)

    img = cam.get_rgba()
    if img is not None and img.size > 0:
        img_array = img[:, :, :3].copy()
        if img_array.dtype != np.uint8:
            max_val = float(img_array.max()) if img_array.size > 0 else 1.0
            img_array = (img_array * 255.0).astype(np.uint8) if max_val <= 1.0 else img_array.astype(np.uint8)
        try:
            Image.fromarray(img_array).save(str(out_path))
            print(f"[sage3d] Saved {out_path.name}")
        except PermissionError:
            print(f"[sage3d] ERROR: Permission denied writing to {out_path}")
            print(f"  Fix: sudo chown -R $USER:$USER {out_path.parent}")
            raise
    else:
        try:
            placeholder = Image.new("RGB", resolution, color=(0, 0, 0))
            placeholder.save(str(out_path))
            print(f"[sage3d] WARN: Empty capture, saved placeholder {out_path.name}")
        except PermissionError:
            print(f"[sage3d] ERROR: Permission denied. Fix: sudo chown -R $USER:$USER {out_path.parent}")
            raise

    # Cleanup
    try:
        world.clear()
        omni.usd.get_context().close_stage()
    except Exception:
        pass

    print("[sage3d] Done.")
    if args.headless:
        simulation_app.close()
    else:
        print("[sage3d] GUI open. Ctrl+C to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
        except KeyboardInterrupt:
            pass
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
