#!/usr/bin/env python3
"""
Render a single indoor view for an InteriorAgent scene in Isaac Sim.

Logic matches internscenes: open stage first, compute camera from stage bbox.
1) Open USD, compute world bbox from stage (same coord system as geometry)
2) Try USD Perspective if camera near scene; else bbox-based egocentric view.
   (rooms.json polygon coordinates may not align with USD stage; use stage bbox only)
3) No extra lights (scene has its own lighting).

Run with Isaac Sim:
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh filter_test/interioragent/render_interioragent_images.py \\
        --scene-id kujiale_0003 --headless

Output: visualization/interioragent/render/{scene_id}/indoor.png
"""

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import carb.settings
from isaacsim import SimulationApp
from PIL import Image

parser = argparse.ArgumentParser(
    description="Render one indoor view per InteriorAgent scene."
)
parser.add_argument(
    "--scene-id",
    type=str,
    required=True,
    help="Scene id, e.g. 'kujiale_0003'.",
)
parser.add_argument(
    "--data-root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InteriorAgent",
    help="Root directory for InteriorAgent scenes.",
)
parser.add_argument(
    "--output-dir",
    type=str,
    default="/home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/interioragent/render",
    help="Output root: renders go to <output-dir>/{scene_id}/indoor.png",
)
parser.add_argument(
    "--width",
    type=int,
    default=1024,
)
parser.add_argument(
    "--height",
    type=int,
    default=768,
)
parser.add_argument(
    "--headless",
    action="store_true",
)
args, unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import omni.replicator.core as rep  # noqa: E402
from omni.isaac.core.utils.stage import open_stage, get_current_stage  # noqa: E402
from pxr import Usd, UsdGeom, Sdf  # noqa: E402

def get_camera_from_usd_perspective(
    usd_path: Path,
    scene_dir: Path,
    bounds_min: Optional[List[float]] = None,
    bounds_max: Optional[List[float]] = None,
) -> Optional[Tuple[List[float], List[float], List[float]]]:
    """
    Read Perspective camera from USDA. Valid only if position is near the scene
    (reject far-away corrupted views like kujiale_0004 pos=(-116,33)).
    """
    try:
        text = usd_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    match = re.search(
        r"dictionary\s+Perspective\s*=\s*\{\s*"
        r"double3\s+position\s*=\s*\(([^)]+)\)\s*"
        r"double3\s+target\s*=\s*\(([^)]+)\)",
        text,
        re.DOTALL,
    )
    if not match:
        return None
    pos_str, tgt_str = match.group(1), match.group(2)
    try:
        pos = [float(x.strip()) for x in pos_str.split(",")]
        tgt = [float(x.strip()) for x in tgt_str.split(",")]
    except ValueError:
        return None
    if len(pos) != 3 or len(tgt) != 3:
        return None

    # Only validate: camera must be near scene (reject kujiale_0004-style far views)
    if bounds_min is not None and bounds_max is not None:
        cx = (bounds_min[0] + bounds_max[0]) / 2
        cy = (bounds_min[1] + bounds_max[1]) / 2
        cz = (bounds_min[2] + bounds_max[2]) / 2
        diag = (
            (bounds_max[0] - bounds_min[0]) ** 2
            + (bounds_max[1] - bounds_min[1]) ** 2
            + (bounds_max[2] - bounds_min[2]) ** 2
        ) ** 0.5
        max_dist = max(diag * 2.5, 20.0)
        dist = (
            (pos[0] - cx) ** 2 + (pos[1] - cy) ** 2 + (pos[2] - cz) ** 2
        ) ** 0.5
        if dist > max_dist:
            return None

    up = [0.0, 0.0, 1.0]
    return (pos, tgt, up)


def get_camera_from_bbox(
    bounds_min: List[float],
    bounds_max: List[float],
) -> Tuple[List[float], List[float], List[float]]:
    """
    Fallback: egocentric-style view from corner, looking at center.
    """
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    z_max = bounds_max[2]

    ego_inset = 0.5
    ego_x = bounds_max[0] - ego_inset
    ego_y = bounds_max[1] - ego_inset
    ego_x = ego_x - 0.4 * (ego_x - cx)
    ego_y = ego_y - 0.4 * (ego_y - cy)
    eye_z = min(max(bounds_min[2] + 1.7, bounds_min[2] + 0.5), z_max - 0.2)

    position = [ego_x, ego_y, eye_z]
    target = [cx, cy, eye_z - 0.2]
    up = [0.0, 0.0, 1.0]
    return (position, target, up)


def compute_stage_world_bbox(stage) -> Tuple[Optional[List[float]], Optional[List[float]]]:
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


def create_and_render_camera(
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

        # Warmup + render (internscenes: 20 updates + 4 subframes; hssd uses 60 warmup + 8 subframes)
        for _ in range(60):
            simulation_app.update()
        rep.orchestrator.step(rt_subframes=8)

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
    dst = output_dir / "indoor.png"
    img.save(dst)
    print(f"[render] Saved indoor.png to {dst}")


def main() -> None:
    scene_id = args.scene_id
    data_root = Path(args.data_root).resolve()
    scene_dir = data_root / scene_id
    output_root = Path(args.output_dir).resolve()
    renders_dir = output_root / scene_id

    usd_path = scene_dir / f"{scene_id}.usda"
    if not usd_path.exists():
        usd_path = scene_dir / f"{scene_id}.usd"
    if not usd_path.exists():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    renders_dir.mkdir(parents=True, exist_ok=True)

    print(f"[render] Scene: {scene_id}")
    print(f"[render] USD: {usd_path}")
    print(f"[render] Output: {renders_dir}")

    if not open_stage(str(usd_path)):
        raise RuntimeError(f"Failed to open USD: {usd_path}")

    stage = get_current_stage()
    bounds_min, bounds_max = compute_stage_world_bbox(stage)
    if bounds_min is None or bounds_max is None:
        raise RuntimeError("Stage has no geometry bbox")

    # Use USD Perspective (patch bad scenes first: python3 patch_perspective_usda.py).
    pose = get_camera_from_usd_perspective(
        usd_path, scene_dir, bounds_min, bounds_max
    )
    if pose is not None:
        print(f"[render] Using USD Perspective camera")
    else:
        pose = get_camera_from_bbox(bounds_min, bounds_max)
        print(f"[render] Using bbox-based camera (USD Perspective invalid)")

    position, target, up = pose

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    rep.orchestrator.preview()

    create_and_render_camera(
        position=position,
        target=target,
        up=up,
        output_dir=renders_dir,
        width=args.width,
        height=args.height,
    )

    print("[render] Done.")
    if args.headless:
        simulation_app.close()
    else:
        print("[render] GUI open. Ctrl+C to exit.")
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
