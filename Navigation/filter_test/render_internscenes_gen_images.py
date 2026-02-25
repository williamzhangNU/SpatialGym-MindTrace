#!/usr/bin/env python3
"""
Render RGB images for a single InternScenes-Gen scene in Isaac Sim using precomputed camera poses.

This script is meant to be run with Isaac Sim's python:

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    /home/user/isaacsim/python.sh render_internscenes_gen_images.py \\
        --scene-id bathroom/0

It expects:
- USD:
    /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted/<room_type>/<scene_index>/composed_scene.usd
- Camera poses JSON (from render_internscenes_gen_single.py):
    /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted/<room_type>/<scene_index>/renders/camera_poses.json

It will:
1) Open the USD scene
2) Add basic lighting (DomeLight + DistantLight) if needed
3) For each camera pose in camera_poses.json, create a camera and render an RGB image
4) Save images under:
    Converted/<room_type>/<scene_index>/renders/<view_id>.png
"""

import argparse
import os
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
from pxr import UsdLux, Sdf, Gf  # noqa: E402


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
    dome.CreateIntensityAttr(3.0)  # default 1.0, slightly brighter
    dome.CreateExposureAttr(9.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    print(f"[render-images] Created FilterTest DomeLight at {dome_path}")

    # Distant light similar to /OmniKit_Viewport_LightRig/Lights/DistantLight
    dist_path = Sdf.Path("/World/FilterTest_DistantLight")
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(2.5)  # default 1.0, slightly brighter
    dist.CreateExposureAttr(10.0)
    dist.CreateAngleAttr(0.53)
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    # Match the default orientation approximately: rotateXYZ = (55, 0, 135)
    xform_prim = stage.GetPrimAtPath(dist_path)
    if xform_prim:
        rot_attr = xform_prim.GetAttribute("xformOp:rotateXYZ")
        if not rot_attr:
            rot_attr = xform_prim.CreateAttribute("xformOp:rotateXYZ", Sdf.ValueTypeNames.Float3)
        rot_attr.Set(Gf.Vec3f(55.0, 0.0, 135.0))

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
    camera_poses_path = renders_dir / args.camera_poses_name

    if not camera_poses_path.exists():
        raise FileNotFoundError(
            f"Camera poses JSON not found for scene {scene_id}: {camera_poses_path}\n"
            f"Please run render_internscenes_gen_single.py first."
        )

    print(f"[render-images] Scene id: {scene_id}")
    print(f"[render-images] USD path: {usd_path}")
    print(f"[render-images] Camera poses: {camera_poses_path}")

    # Open stage
    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    # Ensure we have some basic lighting
    ensure_lights()

    # Configure replicator to capture on explicit orchestrator steps (not on Play)
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    # Initialize replicator rendering pipeline
    rep.orchestrator.preview()

    # Read camera poses
    poses = read_camera_poses(camera_poses_path)
    cameras = poses.get("cameras", [])
    if not cameras:
        print(f"[render-images] No cameras found in {camera_poses_path}")
        simulation_app.close()
        return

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
    main()

