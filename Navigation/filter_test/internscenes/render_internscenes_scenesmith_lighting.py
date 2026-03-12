#!/usr/bin/env python3
"""
Render InternScenes-Gen scene with Scenesmith-style lighting.

Same camera logic as render_internscenes_gen_images.py (top, corner_ne, egocentric),
but uses Scenesmith lighting from render_scenesmith_images.py:
- World/Background: light peach ambient
- 1x Point light at (4, 1, 6), 1000W equivalent

Run with Isaac Sim:

    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh filter_test/internscenes/render_internscenes_scenesmith_lighting.py \\
        --scene-id bedroom/10043 --headless

Output (by default): filter_test/internscenes/renders_scenesmith_light/bedroom/10043/
    top.png, egocentric.png, corner_ne.png
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import carb.settings
from isaacsim import SimulationApp
from PIL import Image

parser = argparse.ArgumentParser(
    description="Render InternScenes with Scenesmith-style lighting (top, egocentric, corner)."
)
parser.add_argument("--scene-id", type=str, default="bedroom/10043", help="e.g. bedroom/10043")
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InternScenes-Gen",
    help="Root for InternScenes-Gen (bedroom/, diningroom/, livingroom/).",
)
parser.add_argument(
    "--output-root",
    type=str,
    default="/home/user/jingwen/SpatialGym/Navigation/filter_test/internscenes/renders_scenesmith_light",
    help="Output root: <output_root>/bedroom/10043/top.png etc.",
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
    """Compute world bbox of all geometry."""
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
) -> List[Dict[str, Any]]:
    """InternScenes-style camera poses: top, corner_ne, egocentric."""
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    ez = bounds_max[2] - bounds_min[2]
    max_extent_xy = max(ex, ey)
    z_max = bounds_max[2]

    top_cam_z = z_max + 1.5 * max_extent_xy
    top_position = [cx, cy, top_cam_z]
    top_target = [cx, cy, cz]
    top_up = [0.0, 1.0, 0.0]

    corner_cam_z = z_max + 0.4 * max_extent_xy
    inset_x = 0.45 * ex
    inset_y = 0.45 * ey
    corner_sw_pos = [cx - inset_x, cy - inset_y, corner_cam_z]
    target_z = cz + 0.2 * ez
    corner_target = [cx, cy, target_z]
    corner_up = [0.0, 0.0, 1.0]

    ego_inset = 0.5
    ego_x = bounds_max[0] - ego_inset
    ego_y = bounds_max[1] - ego_inset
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


# Scenesmith native Blender constants (from render_scenesmith_images.py)
BACKGROUND_COLOR_LIGHT_PEACH = (1.0, 0.855, 0.725)
DEFAULT_LIGHT_ENERGY = 1000
DEFAULT_LIGHT_POSITION = (4.0, 1.0, 6.0)


def ensure_lights_scenesmith_style() -> None:
    """Scenesmith-style lighting: light peach DomeLight + 1 Point light at (4,1,6). Brighter for InternScenes."""
    stage = get_current_stage()

    dome_path = Sdf.Path("/World/FilterTest_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(3.0)   # slightly brighter ambient
    dome.CreateExposureAttr(11.2)
    dome.CreateColorAttr(Gf.Vec3f(*BACKGROUND_COLOR_LIGHT_PEACH))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)

    point_pos = DEFAULT_LIGHT_POSITION
    light_path = Sdf.Path("/World/FilterTest_DefaultLight")
    light = UsdLux.SphereLight.Define(stage, light_path)
    light.CreateIntensityAttr(310000.0)   # slightly brighter fill
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    light.CreateTreatAsPointAttr(True)
    light.CreateRadiusAttr(0.02)

    prim = stage.GetPrimAtPath(light_path)
    if not prim.HasAttribute("xformOp:translate"):
        UsdGeom.Xformable(prim).AddTranslateOp()
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*point_pos))

    print("[internscenes-scenesmith-light] Applied Scenesmith-style lighting (peach dome + point light)")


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
    print(f"[internscenes-scenesmith-light] Saved {output_path.name}")


def main() -> None:
    scene_id = args.scene_id
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()

    try:
        room_type, scene_index = scene_id.split("/", 1)
    except ValueError:
        raise ValueError(f"scene-id must be 'room_type/scene_index', got: {scene_id}")

    usd_path = data_root / room_type / scene_index / "composed_scene.usd"
    if not usd_path.exists():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    out_dir = output_root / room_type / scene_index
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[internscenes-scenesmith-light] Scene: {scene_id}, USD: {usd_path}")

    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open stage: {usd_path}")

    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    ensure_lights_scenesmith_style()

    if bounds_min is None or bounds_max is None:
        raise RuntimeError("Stage has no geometry bbox")

    cameras = make_camera_poses_from_bounds(bounds_min, bounds_max)

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    for cam in cameras:
        view_id = cam["view_id"]
        out_path = out_dir / f"{view_id}.png"
        create_and_render_camera(
            view_id=view_id,
            position=cam["position"],
            target=cam["target"],
            output_path=out_path,
            width=args.width,
            height=args.height,
        )

    print(f"[internscenes-scenesmith-light] Done. Output: {out_dir}")
    if args.headless:
        simulation_app.close()
    else:
        print("[internscenes-scenesmith-light] GUI open. Ctrl+C to exit.")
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
