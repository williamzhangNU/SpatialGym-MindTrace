#!/usr/bin/env python3
"""
Render top and corner views for a single Scenesmith scene in Isaac Sim.

Uses InternScenes camera logic (bbox-based top + corner).
Lighting matches Scenesmith native Blender setup:
- World/Background: light peach ambient (render_settings.BACKGROUND_COLOR_LIGHT_PEACH)
- 1x Point light at (4, 1, 6), 1000W (renderer.DEFAULT_LIGHT_ENERGY, DEFAULT_LIGHT_POSITION)

Run with Isaac Sim:

    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh filter_test/scenesmith/render_scenesmith_images.py \\
        --scene-id house/scene_047 --headless

Output:
    visualization/scenesmith/render/house/scene_047_top.png
    visualization/scenesmith/render/house/scene_047_corner.png
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import carb.settings
from isaacsim import SimulationApp
from PIL import Image

parser = argparse.ArgumentParser(description="Render top + corner for one Scenesmith scene.")
parser.add_argument("--scene-id", type=str, required=True, help="e.g. 'house/scene_047' or 'room/scene_000'")
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/scenesmith",
    help="Root for scenesmith (House/, Room/).",
)
parser.add_argument(
    "--output-root",
    type=str,
    default="/home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/scenesmith/render",
    help="Output root: <output_root>/house/scene_047_top.png etc.",
)
parser.add_argument("--width", type=int, default=1024)
parser.add_argument("--height", type=int, default=768)
parser.add_argument("--headless", action="store_true")
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.replicator.core as rep  # noqa: E402
from omni.isaac.core.utils.stage import get_current_stage, open_stage  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


def compute_stage_world_bbox(stage) -> tuple:
    """Compute world bbox of all geometry. Returns (bounds_min, bounds_max) or (None, None)."""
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


def make_top_and_corner_poses(
    bounds_min: List[float],
    bounds_max: List[float],
) -> List[Dict[str, Any]]:
    """
    InternScenes-style camera poses: top + one corner.
    Same logic as render_internscenes_gen_images.make_camera_poses_from_bounds.
    """
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    ez = bounds_max[2] - bounds_min[2]
    max_extent_xy = max(ex, ey)
    z_max = bounds_max[2]

    # Top view
    top_cam_z = z_max + 1.5 * max_extent_xy
    top_position = [cx, cy, top_cam_z]
    top_target = [cx, cy, cz]
    top_up = [0.0, 1.0, 0.0]

    # Corner (SW position looking toward center, same as internscenes corner_ne view)
    corner_cam_z = z_max + 0.4 * max_extent_xy
    inset_x = 0.45 * ex
    inset_y = 0.45 * ey
    corner_sw_pos = [cx - inset_x, cy - inset_y, corner_cam_z]
    target_z = cz + 0.2 * ez
    corner_target = [cx, cy, target_z]
    corner_up = [0.0, 0.0, 1.0]

    return [
        {"view_id": "top", "position": top_position, "target": top_target, "up": top_up},
        {"view_id": "corner", "position": corner_sw_pos, "target": corner_target, "up": corner_up},
    ]


# Scenesmith native Blender constants (renderer.py, render_settings.py)
BACKGROUND_COLOR_LIGHT_PEACH = (1.0, 0.855, 0.725)
DEFAULT_LIGHT_ENERGY = 1000
DEFAULT_LIGHT_POSITION = (4.0, 1.0, 6.0)


def ensure_lights() -> None:
    """Match Scenesmith native Blender lighting: World (light peach) + 1 Point light.

    From scenesmith/agent_utils/blender/render_settings.py:
        setup_regular_world() -> Background = BACKGROUND_COLOR_LIGHT_PEACH
    From scenesmith/agent_utils/blender/renderer.py:
        add_default_light_source() -> POINT at DEFAULT_LIGHT_POSITION, DEFAULT_LIGHT_ENERGY
    """
    stage = get_current_stage()

    # World/Background: light peach ambient (DomeLight substitutes Blender Background)
    dome_path = Sdf.Path("/World/FilterTest_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(1.3)
    dome.CreateExposureAttr(9.5)
    dome.CreateColorAttr(Gf.Vec3f(*BACKGROUND_COLOR_LIGHT_PEACH))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)

    # Point light at DEFAULT_LIGHT_POSITION (4, 1, 6) - same as Blender add_default_light_source
    point_pos = DEFAULT_LIGHT_POSITION

    light_path = Sdf.Path("/World/FilterTest_DefaultLight")
    light = UsdLux.SphereLight.Define(stage, light_path)
    light.CreateIntensityAttr(100000.0)  # UsdLux scale; Blender DEFAULT_LIGHT_ENERGY=1000W
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    light.CreateTreatAsPointAttr(True)
    light.CreateRadiusAttr(0.02)

    prim = stage.GetPrimAtPath(light_path)
    xform = UsdGeom.Xformable(prim)
    if not prim.HasAttribute("xformOp:translate"):
        xform.AddTranslateOp()
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*point_pos))


def create_and_render_camera(
    view_id: str,
    position: List[float],
    target: List[float],
    output_path: Path,
    width: int,
    height: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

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

    if isinstance(rgb_data, np.ndarray):
        img_array = rgb_data
    else:
        img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

    if img_array.dtype != np.uint8:
        max_val = float(img_array.max()) if img_array.size > 0 else 1.0
        img_array = (img_array * 255.0).astype(np.uint8) if max_val <= 1.0 else img_array.astype(np.uint8)

    Image.fromarray(img_array).save(output_path)
    print(f"[scenesmith] Saved {output_path.name} to {output_path}")


def main() -> None:
    scene_id = args.scene_id
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()

    try:
        cat, scene_name = scene_id.split("/", 1)  # house/scene_047 or room/scene_000
    except ValueError:
        raise ValueError(f"scene-id must be 'house/scene_XXX' or 'room/scene_XXX', got: {scene_id}")

    cat_cap = cat.capitalize()  # House, Room
    scene_dir = data_root / cat_cap / scene_name
    usda_name = f"scene_{scene_name}.usda"
    usd_path = scene_dir / "mujoco" / "usd" / usda_name

    if not usd_path.exists():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    out_cat = output_root / cat  # house or room (lowercase for output)
    out_cat.mkdir(parents=True, exist_ok=True)

    print(f"[scenesmith] Scene: {scene_id}, USD: {usd_path}")

    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open stage: {usd_path}")

    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    ensure_lights()
    if bounds_min is None or bounds_max is None:
        raise RuntimeError("Stage has no geometry bbox")

    cameras = make_top_and_corner_poses(bounds_min, bounds_max)

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    for cam in cameras:
        view_id = cam["view_id"]
        out_path = out_cat / f"{scene_name}_{view_id}.png"
        create_and_render_camera(
            view_id=view_id,
            position=cam["position"],
            target=cam["target"],
            output_path=out_path,
            width=args.width,
            height=args.height,
        )

    print("[scenesmith] Done.")
    if args.headless:
        simulation_app.close()
    else:
        print("[scenesmith] GUI open. Ctrl+C to exit.")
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
