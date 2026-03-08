#!/usr/bin/env python3
"""
Render RGB images for a single SAGE-10k scene in Isaac Sim.

This script is meant to be run with Isaac Sim's python:

    /home/user/isaacsim/python.sh render_sage10k_images.py \
        --scene-dir /path/to/scene_dir

It will:
1) Open the composed USDA scene
2) Compute world bbox of all geometry in the stage and derive camera poses
3) Add IsaacLab-style room lighting (DomeLight + four corner SphereLights)
4) Render RGB images into <scene_dir>/render/
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import carb.settings
import numpy as np
from isaacsim import SimulationApp
from PIL import Image

parser = argparse.ArgumentParser(description="Render SAGE-10k scene images with Isaac Sim.")
parser.add_argument(
    "--scene-dir",
    type=str,
    required=True,
    help="Path to a single SAGE-10k scene folder.",
)
parser.add_argument(
    "--scene-path",
    type=str,
    default=None,
    help="Optional full path to scene USDA/USD. Default: <scene-dir>/scene_composed.usda",
)
parser.add_argument(
    "--renders-subdir",
    type=str,
    default="render",
    help="Subdirectory under the scene folder to store rendered images and camera poses.",
)
parser.add_argument(
    "--camera-poses-name",
    type=str,
    default="camera_poses.json",
    help="Filename of the camera poses JSON inside the render subdir.",
)
parser.add_argument(
    "--width",
    type=int,
    default=1280,
    help="Render width in pixels.",
)
parser.add_argument(
    "--height",
    type=int,
    default=720,
    help="Render height in pixels.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run Isaac Sim in headless mode (no GUI).",
)
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.replicator.core as rep  # noqa: E402
from omni.isaac.core.utils.stage import get_current_stage, open_stage  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


def compute_stage_world_bbox(stage) -> tuple:
    # SAGE-10k exported meshes currently author a placeholder extent of [-100, 100],
    # so UsdGeom.BBoxCache gives a wildly oversized bbox. Compute bounds directly
    # from mesh points transformed into world space instead.
    world_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    world_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    found_mesh = False

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points_attr = mesh.GetPointsAttr()
        points = points_attr.Get()
        if not points:
            continue

        points_np = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in points], dtype=np.float64)
        local_min = points_np.min(axis=0)
        local_max = points_np.max(axis=0)

        corners_local = [
            Gf.Vec3d(x, y, z)
            for x in (local_min[0], local_max[0])
            for y in (local_min[1], local_max[1])
            for z in (local_min[2], local_max[2])
        ]

        xformable = UsdGeom.Xformable(prim)
        world_xf = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        corners_world = np.array(
            [[float(v[0]), float(v[1]), float(v[2])] for v in (world_xf.Transform(c) for c in corners_local)],
            dtype=np.float64,
        )

        world_min = np.minimum(world_min, corners_world.min(axis=0))
        world_max = np.maximum(world_max, corners_world.max(axis=0))
        found_mesh = True

    if not found_mesh:
        return (None, None)

    bounds_min = world_min.tolist()
    bounds_max = world_max.tolist()
    return (bounds_min, bounds_max)


def load_primary_room(scene_dir: Path) -> Dict[str, Any]:
    layout_paths = sorted(scene_dir.glob("layout_*.json"))
    if len(layout_paths) != 1:
        raise RuntimeError(f"Expected exactly one layout_*.json in {scene_dir}, found {len(layout_paths)}")
    data = json.loads(layout_paths[0].read_text(encoding="utf-8"))
    rooms = data.get("rooms") or []
    if not rooms:
        raise RuntimeError(f"No rooms found in {layout_paths[0]}")
    return rooms[0]


def room_center_and_scales(room: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    pos = room["position"]
    dims = room["dimensions"]
    center = np.array(
        [
            float(pos["x"]) + float(dims["width"]) * 0.5,
            float(pos["y"]) + float(dims["length"]) * 0.5,
            float(pos["z"]) + float(dims["height"]) * 0.5,
        ],
        dtype=np.float64,
    )
    scales = np.array(
        [
            float(dims["width"]),
            float(dims["length"]),
            float(dims["height"]),
        ],
        dtype=np.float64,
    )
    return center, scales


def get_full_view_camera_sampling(
    room_center: np.ndarray,
    room_scales: np.ndarray,
    resolution: Tuple[int, int],
    horizontal_angle_deg: float,
    vertical_angle_deg: float,
    fov_deg: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    width, length, height = [float(v) for v in room_scales]
    res_height, res_width = resolution
    aspect_ratio = res_width / max(float(res_height), 1.0)
    lookat_pos = np.array(room_center, dtype=np.float64)

    fov_vertical = math.radians(fov_deg)
    fov_horizontal = 2.0 * math.atan(math.tan(fov_vertical / 2.0) * aspect_ratio)
    vertical_angle = math.radians(vertical_angle_deg)

    corners_relative = []
    for dx in (-width / 2.0, width / 2.0):
        for dy in (-length / 2.0, length / 2.0):
            for dz in (-height / 2.0, height / 2.0):
                corners_relative.append(np.array([dx, dy, dz], dtype=np.float64))

    def max_overflow(radius: float, horiz_angle_rad: float) -> float:
        cam_offset = np.array(
            [
                radius * math.cos(vertical_angle) * math.cos(horiz_angle_rad),
                radius * math.cos(vertical_angle) * math.sin(horiz_angle_rad),
                radius * math.sin(vertical_angle),
            ],
            dtype=np.float64,
        )
        forward = -cam_offset / np.linalg.norm(cam_offset)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        focal_y = (res_height / 2.0) / math.tan(fov_vertical / 2.0)
        focal_x = (res_width / 2.0) / math.tan(fov_horizontal / 2.0)
        center_x = res_width / 2.0
        center_y = res_height / 2.0

        worst = 0.0
        for corner in corners_relative:
            to_corner = corner - cam_offset
            x_cam = np.dot(to_corner, right)
            y_cam = np.dot(to_corner, up)
            z_cam = np.dot(to_corner, forward)
            if z_cam <= 0.0:
                return float("inf")
            pixel_x = focal_x * (x_cam / z_cam) + center_x
            pixel_y = center_y - focal_y * (y_cam / z_cam)
            worst = max(worst, -pixel_x, pixel_x - res_width, -pixel_y, pixel_y - res_height)
        return worst

    if width >= length:
        test_angles = [math.radians(90.0), math.radians(270.0)]
    else:
        test_angles = [math.radians(0.0), math.radians(180.0)]

    initial_radius = math.sqrt(width**2 + length**2 + height**2) / max(2.0 * math.tan(fov_vertical / 2.0), 1e-6)
    radius_min = initial_radius * 0.5
    radius_max = initial_radius * 3.0
    for _ in range(20):
        radius_mid = (radius_min + radius_max) * 0.5
        overflow = max(max_overflow(radius_mid, angle) for angle in test_angles)
        if overflow > 0:
            radius_min = radius_mid
        else:
            radius_max = radius_mid
    radius = radius_max * 1.05

    horiz_angle = math.radians(horizontal_angle_deg)
    camera_pos = lookat_pos + np.array(
        [
            radius * math.cos(vertical_angle) * math.cos(horiz_angle),
            radius * math.cos(vertical_angle) * math.sin(horiz_angle),
            radius * math.sin(vertical_angle),
        ],
        dtype=np.float64,
    )
    return camera_pos, lookat_pos


def wall_outward_normal(wall: Dict[str, Any], room: Dict[str, Any]) -> np.ndarray:
    start = np.array(
        [
            float(wall["start_point"]["x"]),
            float(wall["start_point"]["y"]),
            float(wall["start_point"]["z"]),
        ],
        dtype=np.float64,
    )
    end = np.array(
        [
            float(wall["end_point"]["x"]),
            float(wall["end_point"]["y"]),
            float(wall["end_point"]["z"]),
        ],
        dtype=np.float64,
    )
    wall_dir = end - start
    wall_dir = wall_dir / np.linalg.norm(wall_dir)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    normal = np.cross(wall_dir, up)

    center, _ = room_center_and_scales(room)
    wall_center = (start + end) * 0.5
    to_center = center - wall_center
    if np.dot(normal[:2], to_center[:2]) > 0:
        normal = -normal
    return normal


def get_hidden_structure_ids(room: Dict[str, Any], camera_pos: List[float], target: List[float]) -> List[str]:
    camera_pos_np = np.array(camera_pos, dtype=np.float64)
    target_np = np.array(target, dtype=np.float64)
    view_dir = target_np - camera_pos_np
    view_dir = view_dir / np.linalg.norm(view_dir)

    hidden_wall_ids = []
    for wall in room.get("walls", []):
        normal = wall_outward_normal(wall, room)
        if np.dot(view_dir[:2], normal[:2]) < -0.3:
            hidden_wall_ids.append(str(wall["id"]))

    hidden_ids = set(hidden_wall_ids)
    wall_id_set = set(hidden_wall_ids)
    for door in room.get("doors", []):
        if str(door.get("wall_id")) in wall_id_set:
            hidden_ids.add(str(door["id"]))
    for window in room.get("windows", []):
        if str(window.get("wall_id")) in wall_id_set:
            hidden_ids.add(str(window["id"]))
    return sorted(hidden_ids)


def make_camera_poses(
    room: Dict[str, Any],
    bounds_min: List[float],
    bounds_max: List[float],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    center, scales = room_center_and_scales(room)
    room_width, room_length, room_height = [float(v) for v in scales]
    longest_axis_angles = [90.0, 270.0] if room_width >= room_length else [0.0, 180.0]

    side_views = []
    for angle in longest_axis_angles:
        position, target = get_full_view_camera_sampling(
            room_center=center,
            room_scales=scales,
            resolution=(height, width),
            horizontal_angle_deg=angle,
            vertical_angle_deg=45.0,
            fov_deg=35.0,
        )
        side_views.append(
            {
                "position": position.tolist(),
                "target": target.tolist(),
                "up": [0.0, 0.0, 1.0],
            }
        )

    side_views.sort(key=lambda item: item["position"][0] + item["position"][1], reverse=True)

    top_position = [
        float(center[0]),
        float(center[1]),
        float(bounds_max[2]) + max(room_width, room_length) * 1.8,
    ]
    top_target = [float(center[0]), float(center[1]), float(center[2])]

    cameras = [
        {"view_id": "top", "position": top_position, "target": top_target, "up": [0.0, 1.0, 0.0], "hide_ids": []},
        {
            "view_id": "corner_ne",
            "position": side_views[0]["position"],
            "target": side_views[0]["target"],
            "up": side_views[0]["up"],
            "hide_ids": get_hidden_structure_ids(room, side_views[0]["position"], side_views[0]["target"]),
        },
        {
            "view_id": "corner_sw",
            "position": side_views[1]["position"],
            "target": side_views[1]["target"],
            "up": side_views[1]["up"],
            "hide_ids": get_hidden_structure_ids(room, side_views[1]["position"], side_views[1]["target"]),
        },
    ]
    return cameras


def ensure_lights(room: Dict[str, Any]) -> None:
    stage = get_current_stage()

    dome_path = Sdf.Path("/World/FilterTest_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(3000.0)
    dome.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)

    pos = room["position"]
    dims = room["dimensions"]
    x_min = float(pos["x"])
    y_min = float(pos["y"])
    z_min = float(pos["z"])
    x_max = x_min + float(dims["width"])
    y_max = y_min + float(dims["length"])
    z_light = z_min + float(dims["height"]) - 0.2
    corner_positions = [
        (x_min + 0.2, y_min + 0.2, z_light),
        (x_max - 0.2, y_min + 0.2, z_light),
        (x_min + 0.2, y_max - 0.2, z_light),
        (x_max - 0.2, y_max - 0.2, z_light),
    ]
    for idx, position in enumerate(corner_positions):
        light_path = Sdf.Path(f"/World/FilterTest_RoomLight_{idx}")
        light = UsdLux.SphereLight.Define(stage, light_path)
        light.CreateIntensityAttr(100000.0)
        light.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
        light.CreateTreatAsPointAttr(True)
        prim = stage.GetPrimAtPath(light_path)
        xform = UsdGeom.Xformable(prim)
        if not prim.HasAttribute("xformOp:translate"):
            xform.AddTranslateOp()
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*position))


def set_structure_visibility(stage, hide_ids: List[str], invisible: bool) -> Dict[str, str]:
    previous: Dict[str, str] = {}
    if not hide_ids:
        return previous

    for prim in stage.Traverse():
        if not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
            continue
        name = prim.GetName()
        if not any(identifier in name for identifier in hide_ids):
            continue
        imageable = UsdGeom.Imageable(prim)
        attr = imageable.GetVisibilityAttr()
        previous[str(prim.GetPath())] = attr.Get() or "inherited"
        attr.Set("invisible" if invisible else "inherited")
    return previous


def restore_structure_visibility(stage, previous: Dict[str, str]) -> None:
    for prim_path, visibility in previous.items():
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
            continue
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set(visibility)


def create_and_render_camera(
    view_id: str,
    position: List[float],
    target: List[float],
    output_dir: Path,
    width: int,
    height: int,
    hide_ids: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = get_current_stage()
    previous_visibility = set_structure_visibility(stage, hide_ids, invisible=True)

    try:
        with rep.new_layer():
            cam = rep.create.camera(position=position, look_at=target)
            render_product = rep.create.render_product(cam, resolution=(width, height))
            rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_annot.attach(render_product)

            for _ in range(20):
                simulation_app.update()
            rep.orchestrator.step(rt_subframes=4)

            rgb_data = rgb_annot.get_data()
            rgb_annot.detach()
    finally:
        restore_structure_visibility(stage, previous_visibility)

    if isinstance(rgb_data, np.ndarray):
        img_array = rgb_data
    else:
        img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

    if img_array.dtype != np.uint8:
        max_val = float(img_array.max()) if img_array.size > 0 else 1.0
        if max_val <= 1.0:
            img_array = (img_array * 255.0).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

    img = Image.fromarray(img_array)
    dst = output_dir / f"{view_id}.png"
    img.save(dst)
    print(f"[render-sage10k] Saved {dst}")


def main() -> None:
    scene_dir = Path(args.scene_dir).resolve()
    scene_path = Path(args.scene_path).resolve() if args.scene_path else scene_dir / "scene_composed.usda"
    room = load_primary_room(scene_dir)
    render_dir = scene_dir / args.renders_subdir
    render_dir.mkdir(parents=True, exist_ok=True)
    camera_poses_path = render_dir / args.camera_poses_name

    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_path}")

    print(f"[render-sage10k] Scene dir: {scene_dir}")
    print(f"[render-sage10k] Scene path: {scene_path}")

    if not open_stage(str(scene_path)):
        raise RuntimeError(f"Failed to open stage: {scene_path}")

    ensure_lights(room)

    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    if bounds_min is None or bounds_max is None:
        raise RuntimeError(f"Failed to compute valid stage bbox for: {scene_path}")

    cameras = make_camera_poses(room, bounds_min, bounds_max, args.width, args.height)
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    ez = bounds_max[2] - bounds_min[2]

    poses = {
        "scene_dir": str(scene_dir),
        "scene_path": str(scene_path),
        "bbox": {
            "min": bounds_min,
            "max": bounds_max,
            "center": [cx, cy, cz],
            "extents": [ex, ey, ez],
        },
        "cameras": cameras,
    }
    camera_poses_path.write_text(json.dumps(poses, indent=2), encoding="utf-8")
    print(f"[render-sage10k] Wrote camera poses to {camera_poses_path}")

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    for cam in cameras:
        create_and_render_camera(
            view_id=cam["view_id"],
            position=cam["position"],
            target=cam["target"],
            output_dir=render_dir,
            width=args.width,
            height=args.height,
            hide_ids=cam.get("hide_ids", []),
        )

    print("[render-sage10k] Done.")
    if args.headless:
        simulation_app.close()
    else:
        print("[render-sage10k] GUI is open. Press Ctrl+C in the terminal to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
        except KeyboardInterrupt:
            print("[render-sage10k] Exiting GUI loop...")
        simulation_app.close()


if __name__ == "__main__":
    main()
