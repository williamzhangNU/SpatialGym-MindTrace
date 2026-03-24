#!/usr/bin/env python3
"""
Render RGB previews for one InternScenes-Gen scene (read-only on dataset USD).

All outputs (PNGs + camera_poses.json) go under this package's outputs/ folder;
nothing is written under Data/ or the scene directory.

Run with Isaac Sim's Python, e.g. (from user account, see run_render_preview.sh):

    cd .../object_sampler/internscenes
    ./run_render_preview.sh --scene-id livingroom/7209

Or arbitrary USD (still writes only under outputs/):

    ./run_render_preview.sh --scene-path /path/to/scene.usd

GUI stays open unless --headless.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import carb.settings
from isaacsim import SimulationApp
from PIL import Image

_DEFAULT_SCENE_ROOT = "/home/user/jingwen/Data/test_subset/internscenes-gen"
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_OUTPUT_ROOT = _THIS_DIR / "outputs"

parser = argparse.ArgumentParser(description="Render InternScenes-Gen scene previews (object_sampler).")
parser.add_argument(
    "--scene-id",
    type=str,
    default="livingroom/7209",
    help="Scene id: <room_type>/<scene_index> (ignored if --scene-path is set).",
)
parser.add_argument(
    "--scene-root",
    type=str,
    default=_DEFAULT_SCENE_ROOT,
    help="Root containing <room_type>/<scene_id>/composed_scene.usd (read-only).",
)
parser.add_argument(
    "--scene-path",
    type=str,
    default="",
    help="Open this USD directly instead of scene-root + scene-id/composed_scene.usd.",
)
parser.add_argument(
    "--output-root",
    type=str,
    default=str(_DEFAULT_OUTPUT_ROOT),
    help="All renders and camera_poses.json go under output-root/<run_name>/.",
)
parser.add_argument(
    "--run-name",
    type=str,
    default="",
    help="Subfolder under output-root (default: preview_<scene_id> or preview_<usd_stem>).",
)
parser.add_argument(
    "--camera-poses-name",
    type=str,
    default="camera_poses.json",
    help="Camera poses filename inside the run output folder.",
)
parser.add_argument("--width", type=int, default=1024, help="Render width.")
parser.add_argument("--height", type=int, default=768, help="Render height.")
parser.add_argument("--headless", action="store_true", help="No GUI window.")
args, _unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.replicator.core as rep  # noqa: E402
from omni.isaac.core.utils.stage import get_current_stage, open_stage  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402


def compute_stage_world_bbox(stage) -> tuple:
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


def read_camera_poses(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_lights() -> None:
    stage = get_current_stage()
    dome_path = Sdf.Path("/World/ObjectSampler_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(2.0)
    dome.CreateExposureAttr(10.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    print(f"[object-sampler] DomeLight at {dome_path}")

    dist_path = Sdf.Path("/World/ObjectSampler_DistantLight")
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(2.5)
    dist.CreateExposureAttr(11.0)
    dist.CreateAngleAttr(0.53)
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    rotate_xyz = (25.0, 0.0, 160.0)
    dist_prim = stage.GetPrimAtPath(dist_path)
    if dist_prim:
        xform = UsdGeom.Xformable(dist_prim)
        if not dist_prim.HasAttribute("xformOp:rotateXYZ"):
            xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*rotate_xyz))
    print(f"[object-sampler] DistantLight at {dist_path}")


def create_and_render_camera(
    view_id: str,
    position: List[float],
    target: List[float],
    up: List[float],
    output_dir: Path,
    width: int,
    height: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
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
        if max_val <= 1.0:
            img_array = (img_array * 255.0).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

    img = Image.fromarray(img_array)
    dst = output_dir / f"{view_id}.png"
    img.save(dst)
    print(f"[object-sampler] Saved {dst}")


def main() -> None:
    scene_id = args.scene_id
    scene_root = Path(args.scene_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()

    if args.scene_path:
        usd_path = Path(args.scene_path).expanduser().resolve()
        if not usd_path.is_file():
            raise FileNotFoundError(f"USD not found: {usd_path}")
        run_name = args.run_name or f"preview_{usd_path.stem}"
        label = str(usd_path)
    else:
        try:
            room_type, scene_index = scene_id.split("/", 1)
        except ValueError:
            raise ValueError(f"scene-id must be '<room_type>/<scene_index>', got: {scene_id}")
        scene_dir = scene_root / room_type / scene_index
        usd_path = scene_dir / "composed_scene.usd"
        if not usd_path.exists():
            raise FileNotFoundError(f"Missing USD for {scene_id}: {usd_path}")
        run_name = args.run_name or f"preview_{room_type}_{scene_index}"
        label = scene_id

    renders_dir = output_root / run_name
    renders_dir.mkdir(parents=True, exist_ok=True)
    camera_poses_path = renders_dir / args.camera_poses_name

    print(f"[object-sampler] scene={label}")
    print(f"[object-sampler] usd={usd_path} (read-only)")
    print(f"[object-sampler] output_dir={renders_dir}")

    if not open_stage(str(usd_path)):
        raise RuntimeError(f"open_stage failed: {usd_path}")

    ensure_lights()

    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    if bounds_min is not None and bounds_max is not None:
        cameras = make_camera_poses_from_bounds(bounds_min, bounds_max, label)
        cx = (bounds_min[0] + bounds_max[0]) * 0.5
        cy = (bounds_min[1] + bounds_max[1]) * 0.5
        cz = (bounds_min[2] + bounds_max[2]) * 0.5
        print(f"[object-sampler] cameras from stage bbox, center=({cx:.2f},{cy:.2f},{cz:.2f})")
        ex = bounds_max[0] - bounds_min[0]
        ey = bounds_max[1] - bounds_min[1]
        ez = bounds_max[2] - bounds_min[2]
        poses = {
            "scene_id": label,
            "usd_path": str(usd_path),
            "bbox": {"min": bounds_min, "max": bounds_max, "center": [cx, cy, cz], "extents": [ex, ey, ez]},
            "cameras": cameras,
        }
        camera_poses_path.write_text(json.dumps(poses, indent=2) + "\n", encoding="utf-8")
    else:
        if camera_poses_path.exists():
            poses = read_camera_poses(camera_poses_path)
            cameras = poses.get("cameras", [])
            print(f"[object-sampler] empty stage bbox; using cached {camera_poses_path}")
        else:
            raise RuntimeError(
                "Stage bbox is empty and no cached camera_poses.json in output dir. "
                f"Check USD geometry or delete output folder and retry: {renders_dir}"
            )

    if not cameras:
        print("[object-sampler] no cameras")
        simulation_app.close()
        return

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    for cam in cameras:
        view_id = cam.get("view_id", "view")
        position = cam.get("position")
        target = cam.get("target")
        up = cam.get("up", [0.0, 0.0, 1.0])
        if position is None or target is None:
            print(f"[object-sampler] skip bad camera: {cam}")
            continue
        create_and_render_camera(
            view_id=view_id,
            position=position,
            target=target,
            up=up,
            output_dir=renders_dir,
            width=args.width,
            height=args.height,
        )

    print("[object-sampler] done.")
    if args.headless:
        simulation_app.close()
    else:
        print("[object-sampler] GUI open; Ctrl+C to exit.")
        try:
            while simulation_app.is_running():
                simulation_app.update()
        except KeyboardInterrupt:
            print("[object-sampler] exit loop")
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[object-sampler] interrupted")
        sys.exit(0)
