"""Render with vIPR=False (black background) for internscenes.

Same as baseline but patches dome's visibleInPrimaryRay to False.

Usage:
    /home/user/isaacsim/python.sh render_nosky_grid.py --scene-id 10038
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--scene-id", type=str, required=True)
parser.add_argument("--data-dir", type=str,
                    default="/home/user/jingwen/Data/test_subset/internscenes-gen")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=6)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_baseline"))
parser.add_argument("--thumb", type=int, default=256)
parser.add_argument("--gutter", type=int, default=8)
parser.add_argument("--camera-res", type=int, default=512)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import spatial_gym  # noqa: E402
import spatial_gym.core  # noqa: E402
import spatial_gym.core.assets  # noqa: E402

def _select_and_flatten_assets(manifest_path, group="scenes", filter_fn=None):
    manifest = spatial_gym.core.assets.load_manifest(manifest_path)
    entries = manifest.get(group, [])
    if filter_fn is not None:
        entries = [e for e in entries if filter_fn(e)]
    return entries

spatial_gym.core.assets.select_and_flatten_assets = _select_and_flatten_assets
spatial_gym.core.select_and_flatten_assets = _select_and_flatten_assets

_SG_NS = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NS:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402


def find_scene(data_dir, scene_id):
    for room_type in ["bedroom", "diningroom", "livingroom"]:
        scene_dir = Path(data_dir) / room_type / scene_id
        usd = scene_dir / "composed_scene.usd"
        wc = scene_dir / "walkable_cells.json"
        ds = scene_dir / "difficulty_scores.json"
        if usd.exists() and wc.exists() and ds.exists():
            return {"id": scene_id, "usd": str(usd), "room_type": room_type,
                    "walkable_cells": str(wc), "difficulty_scores": str(ds)}
    return None


def patch_usd_vipr_false(src_usd):
    """Copy USD dir, set dome vIPR=False."""
    from pxr import Usd, UsdLux, Sdf

    tmp_dir = Path(tempfile.mkdtemp(prefix="nosky_"))
    src_dir = Path(src_usd).parent
    dst_dir = tmp_dir / src_dir.name
    shutil.copytree(str(src_dir), str(dst_dir))
    tmp_usd = dst_dir / Path(src_usd).name

    stage = Usd.Stage.Open(str(tmp_usd))
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            attr = prim.GetAttribute("visibleInPrimaryRay")
            if not attr.IsValid():
                attr = prim.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
            attr.Set(False)
            print(f"  Set vIPR=False on {prim.GetPath()}")

    stage.GetRootLayer().Save()
    return str(tmp_usd), tmp_dir


def main():
    scene_info = find_scene(args.data_dir, args.scene_id)
    if not scene_info:
        print(f"Scene {args.scene_id} not found")
        app.close()
        return

    patched_usd, tmp_dir = patch_usd_vipr_false(scene_info["usd"])

    entry = {
        "id": scene_info["id"], "usd": patched_usd,
        "dataset_type": "internscenes-gen",
        "walkable_cells": scene_info["walkable_cells"],
        "difficulty_scores": scene_info["difficulty_scores"],
        "d1_count": 100, "d2_count": 100, "d3_count": 100,
    }
    manifest_dir = Path(tempfile.mkdtemp(prefix="nosky_m_"))
    manifest_path = manifest_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"scenes": [entry]}))

    diff_data = json.loads(Path(scene_info["difficulty_scores"]).read_text())
    d_min, d_max = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}[args.difficulty]
    matching = [p for p in diff_data.get("pairs", []) if d_min <= p["d"] <= d_max]
    pairs = random.Random(args.seed).sample(matching, min(args.n_tasks, len(matching)))

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import CameraRelocEnvCfg
    env_cfg = CameraRelocEnvCfg()
    env_cfg.manifest = str(manifest_path)
    env_cfg.difficulty = args.difficulty
    env_cfg.num_variations = 1
    env_cfg.num_repeats = len(pairs)
    env_cfg.camera_width = args.camera_res
    env_cfg.camera_height = args.camera_res
    env_cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=env_cfg).unwrapped
    env.reset()

    for i, pair in enumerate(pairs):
        x, y, yaw = pair["goal"]
        env._pos_idx[i, 0] = x
        env._pos_idx[i, 1] = y
        env._yaw_idx[i] = yaw

    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    rgb = env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()
    imgs = [rgb[i] for i in range(len(pairs))]
    env.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = len(imgs)
    room = scene_info["room_type"]
    title = f"{room}/{args.scene_id} — vIPR=False (black background)"
    title_h = 28
    tw = cols * args.thumb + (cols + 1) * args.gutter
    th = args.thumb + 2 * args.gutter + title_h
    grid = Image.new("RGB", (tw, th), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        fnt = ImageFont.load_default()
    draw.text((args.gutter, 6), title, fill=(0, 0, 0), font=fnt)
    for c, img in enumerate(imgs):
        x = args.gutter + c * (args.thumb + args.gutter)
        y = title_h + args.gutter
        im = Image.fromarray(img.astype(np.uint8)).resize(
            (args.thumb, args.thumb), Image.LANCZOS)
        grid.paste(im, (x, y))
    out_png = args.out_dir / f"nosky_{args.scene_id}.png"
    grid.save(out_png)
    print(f"[saved] {out_png}")

    shutil.rmtree(str(tmp_dir), ignore_errors=True)
    shutil.rmtree(str(manifest_dir), ignore_errors=True)
    app.close()


if __name__ == "__main__":
    main()
