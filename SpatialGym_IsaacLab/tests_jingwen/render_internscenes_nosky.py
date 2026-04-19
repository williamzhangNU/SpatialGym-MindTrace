"""Render internscenes 10038 with baked lights but visibleInPrimaryRay=False.

Exploration script — NOT part of the PR.

Same bake lighting as baseline (DomeLight 2.0/10 white + DistantLight 2.5/11 white),
but with ``visibleInPrimaryRay=False`` on both so no sky/background shows through.
Used to prove that brightness is controlled by intensity, not by visibleInPrimaryRay.

Usage:
    /home/user/isaacsim/python.sh render_internscenes_nosky.py
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=str,
                    default="/home/user/jingwen/Data/manifest_test_mixed.json")
parser.add_argument("--scene-id", type=str, default="10038")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=12)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_nosky"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

# ── post-launch imports ──
import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import spatial_gym.environmental  # noqa: F401

DIFF_RANGES = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}


def build_subset_manifest(manifest_path: str, scene_ids: list[str]) -> str:
    raw = json.loads(Path(manifest_path).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    selected = [dict(by_id[sid]) for sid in scene_ids]
    orig_dir = Path(manifest_path).resolve().parent
    for s in selected:
        if not Path(s["usd"]).is_absolute():
            s["usd"] = str((orig_dir / s["usd"]).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix="render_nosky_"))
    out = tmp_dir / "subset.json"
    out.write_text(json.dumps({"scenes": selected}))
    return str(out)


def sample_pairs(diff_path: str, difficulty: int, n: int, seed: int) -> list[dict]:
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = DIFF_RANGES[difficulty]
    matching = [p for p in data.get("pairs", []) if d_min <= p["d"] <= d_max]
    return random.Random(seed).sample(matching, n)


def patch_existing_lights_nosky() -> None:
    """Set visibleInPrimaryRay=False on all existing CameraReloc_* lights.

    Does NOT change intensity/exposure/color — only hides lights from primary rays.
    """
    import omni.usd
    from pxr import Sdf

    stage = omni.usd.get_context().get_stage()
    patched = 0
    for prim in stage.Traverse():
        name = prim.GetName()
        if name in ("CameraReloc_DomeLight", "CameraReloc_DistantLight",
                    "CameraReloc_PointLight"):
            attr = prim.GetAttribute("visibleInPrimaryRay")
            if not attr.IsValid():
                attr = prim.CreateAttribute(
                    "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
            attr.Set(False)
            patched += 1
            print(f"[nosky] patched {prim.GetPath()} visibleInPrimaryRay=False")
    print(f"[nosky] total patched: {patched}")


def compose_grid(goals: np.ndarray, inits: np.ndarray, thumb: int, gutter: int,
                 title: str) -> Image.Image:
    cols, rows = 6, 4
    label_h = 22
    cell_h = thumb + label_h
    title_h = 28
    w = cols * thumb + (cols + 1) * gutter
    h = rows * cell_h + (rows + 1) * gutter + title_h

    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        title_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = title_font = ImageFont.load_default()

    draw.text((gutter, 6), title, fill=(0, 0, 0), font=title_font)
    goal_color = (30, 120, 40)
    init_color = (30, 80, 160)

    def paste(row, col, img, label, tag_rgb):
        x = gutter + col * (thumb + gutter)
        y = title_h + gutter + row * (cell_h + gutter)
        im = Image.fromarray(img.astype(np.uint8)).resize(
            (thumb, thumb), Image.LANCZOS)
        bg.paste(im, (x, y))
        draw.rectangle([x, y + thumb, x + thumb, y + thumb + label_h],
                       fill=tag_rgb)
        draw.text((x + 6, y + thumb + 3), label, fill=(255, 255, 255), font=font)

    for i in range(6):
        paste(0, i, goals[i],     f"GOAL {i}",      goal_color)
        paste(1, i, inits[i],     f"INIT {i}",      init_color)
        paste(2, i, goals[i + 6], f"GOAL {i + 6}",  goal_color)
        paste(3, i, inits[i + 6], f"INIT {i + 6}",  init_color)
    return bg


def write_poses(env, n, pairs, key):
    for i, pair in enumerate(pairs):
        x, y, yaw = pair[key]
        env._pos_idx[i, 0] = x
        env._pos_idx[i, 1] = y
        env._yaw_idx[i] = yaw


def render_pass(env):
    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def main() -> None:
    subset_manifest = build_subset_manifest(args.manifest, [args.scene_id])
    scenes = json.loads(Path(subset_manifest).read_text())["scenes"]
    pairs = sample_pairs(scenes[0]["difficulty_scores"],
                         args.difficulty, args.n_tasks, args.seed)

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )

    cfg = CameraRelocEnvCfg()
    cfg.manifest = subset_manifest
    cfg.difficulty = args.difficulty
    cfg.num_variations = 1
    cfg.num_repeats = args.n_tasks
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    patch_existing_lights_nosky()

    write_poses(env, args.n_tasks, pairs, "goal")
    goal_rgb = render_pass(env)

    write_poses(env, args.n_tasks, pairs, "init")
    init_rgb = render_pass(env)

    env.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = compose_grid(
        goal_rgb[:args.n_tasks], init_rgb[:args.n_tasks],
        thumb=args.thumb, gutter=args.gutter,
        title=f"{args.scene_id} — your bake + visibleInPrimaryRay=False",
    )
    out = args.out_dir / f"grid_{args.scene_id}_nosky.png"
    grid.save(out)
    print(f"[SAVED] {out}  ({grid.size[0]}×{grid.size[1]})")

    app.close()


if __name__ == "__main__":
    main()
