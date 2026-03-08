#!/usr/bin/env python3
"""
Render RGB images for a single InternScenes-Gen scene in Isaac Sim using precomputed camera poses.

This script is meant to be run with Isaac Sim's python:

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    /home/user/isaacsim/python.sh render_internscenes_gen_images.py \\
        --scene-id bathroom/0

It expects:
- USD:
    .../Converted/<room_type>/<scene_index>/composed_scene.usd

It will:
1) Open the USD scene
2) Compute world bbox of all geometry in the stage and derive camera poses from it
   (so top/corner/egocentric views are centered on the actual scene; camera_poses.json is written back)
3) Add basic lighting (DomeLight + DistantLight) if needed
4) For each camera (top, corner_ne, egocentric), render an RGB image and save under:
    Converted/<room_type>/<scene_index>/renders/<view_id>.png
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import carb.settings
from isaacsim import SimulationApp
from PIL import Image

# Parse only our args here; SimulationApp will re-parse sys.argv internally
parser = argparse.ArgumentParser(description="Render InternScenes-Gen scene images from precomputed camera poses.")
parser.add_argument(
    "--scene-id",
    type=str,
    required=True,
    help="Scene id, e.g. 'bathroom/0' or 'livingroom/5000'.",
)
parser.add_argument(
    "--converted-root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted",
    help="Root directory where composed_scene.usd for InternScenes-Gen are stored.",
)
parser.add_argument(
    "--renders-subdir",
    type=str,
    default="renders",
    help="Subdirectory under the scene folder to store renders and camera_poses.json.",
)
parser.add_argument(
    "--camera-poses-name",
    type=str,
    default="camera_poses.json",
    help="Filename of the camera poses JSON inside the renders subdir.",
)
parser.add_argument(
    "--width",
    type=int,
    default=1024,
    help="Render width in pixels.",
)
parser.add_argument(
    "--height",
    type=int,
    default=768,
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
from omni.isaac.core.utils.stage import open_stage, get_current_stage  # noqa: E402
from pxr import Usd, UsdGeom, UsdLux, Sdf, Gf  # noqa: E402


def compute_stage_world_bbox(stage) -> tuple:
    """
    Compute world-space axis-aligned bounding box of all geometry in the stage.
    Returns (bounds_min, bounds_max) as lists [x, y, z], or (None, None) if empty/invalid.
    """
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    root = stage.GetPseudoRoot()
    world_bbox = bbox_cache.ComputeWorldBound(root)
    r = world_bbox.ComputeAlignedRange()
    min_pt = r.GetMin()
    max_pt = r.GetMax()
    bounds_min = [float(min_pt[0]), float(min_pt[1]), float(min_pt[2])]
    bounds_max = [float(max_pt[0]), float(max_pt[1]), float(max_pt[2])]
    if bounds_min[0] > bounds_max[0] or bounds_min[1] > bounds_max[1] or bounds_min[2] > bounds_max[2]:
        return (None, None)
    return (bounds_min, bounds_max)


def make_camera_poses_from_bounds(
    bounds_min: List[float],
    bounds_max: List[float],
    scene_id: str,
) -> List[Dict[str, Any]]:
    """
    Same logic as render_internscenes_gen_single.make_camera_poses_from_bounds.
    Returns list of camera dicts with view_id, position, target, up.
    """
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    ez = bounds_max[2] - bounds_min[2]
    max_extent_xy = max(ex, ey)
    z_max = bounds_max[2]

    top_cam_z = z_max + 1.5 * max_extent_xy  # 2.0 too high
    top_position = [cx, cy, top_cam_z]
    top_target = [cx, cy, cz]
    top_up = [0.0, 1.0, 0.0]

    # Lower corner height so the view is less "from the sky" and room content
    # sits more in the center of the frame instead of at the bottom.
    corner_cam_z = z_max + 0.4 * max_extent_xy
    inset_x = 0.45 * ex
    inset_y = 0.45 * ey
    corner_ne_pos = [cx + inset_x, cy + inset_y, corner_cam_z]
    corner_sw_pos = [cx - inset_x, cy - inset_y, corner_cam_z]
    # Look toward the middle-lower part of the room so walls/furniture fill the frame.
    target_z = cz + 0.2 * ez
    corner_target = [cx, cy, target_z]
    corner_up = [0.0, 0.0, 1.0]

    # Egocentric: same viewpoint as corner_sw (camera at NE corner, looking toward SW/center),
    # but at 1.7m height and level. Use corner_sw's position (corner_ne_pos) with inset
    # to be inside the room, and push further toward center.
    ego_inset = 0.5  # meters from the corner wall
    # corner_sw was at (cx + inset_x, cy + inset_y); inside room = bounds_max - inset
    ego_x = bounds_max[0] - ego_inset
    ego_y = bounds_max[1] - ego_inset
    # Move toward center: blend 40% toward center from corner
    ego_x = ego_x - 0.4 * (ego_x - cx)
    ego_y = ego_y - 0.4 * (ego_y - cy)
    eye_z = min(max(bounds_min[2] + 1.7, bounds_min[2] + 0.5), z_max - 0.2)
    ego_position = [ego_x, ego_y, eye_z]
    ego_target = [cx, cy, eye_z]
    ego_up = [0.0, 0.0, 1.0]

    return [
        {"view_id": "top", "position": top_position, "target": top_target, "up": top_up},
        {"view_id": "corner_ne", "position": corner_sw_pos, "target": corner_target, "up": corner_up},
        {"view_id": "egocentric", "position": ego_position, "target": ego_target, "up": ego_up},
    ]


def read_camera_poses(path: Path) -> Dict[str, Any]:
    import json

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def ensure_lights() -> None:
    """
    Ensure the scene has clear but not over-bright lighting for rendering.

    We recreate a pair of lights that closely match the Omniverse default
    viewport rig (one DomeLight + one DistantLight), but under /World so
    that rendering is independent of the viewport state.
    """
    stage = get_current_stage()

    # Dome light similar to /OmniKit_Viewport_LightRig/Lights/DomeLight
    dome_path = Sdf.Path("/World/FilterTest_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(2.0)  # default 1.0, slightly brighter
    dome.CreateExposureAttr(10.0)  # initial 9.0
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    print(f"[render-images] Created FilterTest DomeLight at {dome_path}")

    # Distant light: must use Xformable.AddRotateXYZOp() so the rotation is in the
    # xform stack (xformOpOrder). Otherwise the light stays at identity and shadows
    # are straight down. (55, 0, 135) matches Omniverse viewport default for side shadows.
    dist_path = Sdf.Path("/World/FilterTest_DistantLight")
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(2.5)  # default 1.0, slightly brighter
    dist.CreateExposureAttr(11.0)  # initial 10.0
    dist.CreateAngleAttr(0.53)
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    DISTANT_LIGHT_ROTATE_XYZ = (25.0, 0.0, 160.0)  # pitch, 0, yaw (degrees) for diagonal shadows
    dist_prim = stage.GetPrimAtPath(dist_path)
    if dist_prim:
        xform = UsdGeom.Xformable(dist_prim)
        if not dist_prim.HasAttribute("xformOp:rotateXYZ"):
            xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*DISTANT_LIGHT_ROTATE_XYZ))

    print(f"[render-images] Created FilterTest DistantLight at {dist_path}")


def create_and_render_camera(
    view_id: str,
    position: List[float],
    target: List[float],
    up: List[float],
    output_dir: Path,
    width: int,
    height: int,
) -> None:
    """
    Create a camera with given pose, render one RGB image using replicator,
    and save it as <view_id>.png in output_dir using the RGB annotator.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with rep.new_layer():
        # Camera at given pose. We rely on the DomeLight + DistantLight
        # created in ensure_lights(), so that the scene has directional
        # shadows and is not over-lit from all directions.
        cam = rep.create.camera(
            position=position,
            look_at=target,
        )

        render_product = rep.create.render_product(cam, resolution=(width, height))

        # Use RGB annotator
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(render_product)

        # Let simulation run a bit, then render a few subframes to converge
        for _ in range(20):
            simulation_app.update()
        rep.orchestrator.step(rt_subframes=4)

        rgb_data = rgb_annot.get_data()
        rgb_annot.detach()

    # Convert to numpy array if needed (match camera_test static render logic)
    if isinstance(rgb_data, np.ndarray):
        img_array = rgb_data
    else:
        img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

    # Convert to uint8 if needed; Replicator often returns floats in [0, 1]
    if img_array.dtype != np.uint8:
        max_val = float(img_array.max()) if img_array.size > 0 else 1.0
        if max_val <= 1.0:
            img_array = (img_array * 255.0).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

    img = Image.fromarray(img_array)
    dst = output_dir / f"{view_id}.png"
    img.save(dst)
    print(f"[render-images] Saved {view_id} image to {dst}")


def main() -> None:
    scene_id = args.scene_id
    converted_root = Path(args.converted_root).resolve()

    try:
        room_type, scene_index = scene_id.split("/", 1)
    except ValueError:
        raise ValueError(f"scene-id must be of form '<room_type>/<scene_index>', got: {scene_id}")

    scene_dir = converted_root / room_type / scene_index
    usd_path = scene_dir / "composed_scene.usd"

    if not usd_path.exists():
        raise FileNotFoundError(f"USD file not found for scene {scene_id}: {usd_path}")

    renders_dir = scene_dir / args.renders_subdir
    renders_dir.mkdir(parents=True, exist_ok=True)
    camera_poses_path = renders_dir / args.camera_poses_name

    print(f"[render-images] Scene id: {scene_id}")
    print(f"[render-images] USD path: {usd_path}")

    # Open stage
    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    # Ensure we have some basic lighting
    ensure_lights()

    # Compute camera poses from the actual USD stage bbox so the view is centered
    # on the rendered geometry (avoids StructureMesh vs composed-scene mismatch).
    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    if bounds_min is not None and bounds_max is not None:
        cameras = make_camera_poses_from_bounds(bounds_min, bounds_max, scene_id)
        cx = (bounds_min[0] + bounds_max[0]) * 0.5
        cy = (bounds_min[1] + bounds_max[1]) * 0.5
        cz = (bounds_min[2] + bounds_max[2]) * 0.5
        print(f"[render-images] Camera poses from USD stage bbox; center=({cx:.2f}, {cy:.2f}, {cz:.2f})")
        # Write back so camera_poses.json stays in sync with what we rendered
        import json
        ex = bounds_max[0] - bounds_min[0]
        ey = bounds_max[1] - bounds_min[1]
        ez = bounds_max[2] - bounds_min[2]
        poses = {
            "scene_id": scene_id,
            "bbox": {"min": bounds_min, "max": bounds_max, "center": [cx, cy, cz], "extents": [ex, ey, ez]},
            "cameras": cameras,
        }
        with camera_poses_path.open("w", encoding="utf-8") as f:
            json.dump(poses, f, indent=2)
    else:
        # Fallback: use precomputed camera_poses.json if stage bbox was empty
        if not camera_poses_path.exists():
            raise FileNotFoundError(
                f"Stage has no geometry bbox and no camera poses file: {camera_poses_path}"
            )
        poses = read_camera_poses(camera_poses_path)
        cameras = poses.get("cameras", [])
        print(f"[render-images] Using camera poses from {camera_poses_path}")

    if not cameras:
        print(f"[render-images] No cameras to render")
        simulation_app.close()
        return

    # Configure replicator to capture on explicit orchestrator steps (not on Play)
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    # Initialize replicator rendering pipeline
    rep.orchestrator.preview()

    # Render each view
    for cam in cameras:
        view_id = cam.get("view_id", "view")
        position = cam.get("position")
        target = cam.get("target")
        up = cam.get("up", [0.0, 0.0, 1.0])

        if position is None or target is None:
            print(f"[render-images] Skipping camera without position/target: {cam}")
            continue

        view_output_dir = renders_dir  # all views into same renders dir
        create_and_render_camera(
            view_id=view_id,
            position=position,
            target=target,
            up=up,
            output_dir=view_output_dir,
            width=args.width,
            height=args.height,
        )

    print("[render-images] Done.")

    # If running headless, we can safely close the SimulationApp now.
    # If not headless, keep the GUI window open so you can inspect the scene.
    if args.headless:
        simulation_app.close()
    else:
        print("[render-images] GUI is open. Press Ctrl+C in the terminal to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
        except KeyboardInterrupt:
            print("[render-images] Exiting GUI loop...")
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[render-images] Interrupted by user (Ctrl+C). Exiting.")
        sys.exit(0)

