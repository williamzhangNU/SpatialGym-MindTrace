"""Render internscenes 10038 with bake lighting + grey backdrop (post-process).

Exploration script — NOT part of the PR.

Bake lights stay (visibleInPrimaryRay=False so backdrop is pure black).
After the single render pass we detect near-black pixels (sum < threshold)
and replace them in numpy with different grey levels — one render, many
backdrop colors. This sidesteps Kit's backdrop-picking entirely.

Usage:
    /home/user/isaacsim/python.sh render_internscenes_grey_bg.py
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
parser.add_argument("--n-tasks", type=int, default=6)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_grey"))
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
from PIL import Image, ImageDraw, ImageFont

import spatial_gym.environmental  # noqa: F401

DIFF_RANGES = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}
GREY_LEVELS = [60, 100, 140]  # 8-bit grey values (dark → light)
BLACK_THRESHOLD = 3  # pixel sum below this counts as backdrop


def build_subset_manifest(manifest_path: str, scene_ids: list[str]) -> str:
    raw = json.loads(Path(manifest_path).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    selected = [dict(by_id[sid]) for sid in scene_ids]
    orig_dir = Path(manifest_path).resolve().parent
    for s in selected:
        if not Path(s["usd"]).is_absolute():
            s["usd"] = str((orig_dir / s["usd"]).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix="render_grey_"))
    out = tmp_dir / "subset.json"
    out.write_text(json.dumps({"scenes": selected}))
    return str(out)


def sample_pairs(diff_path: str, difficulty: int, n: int, seed: int) -> list[dict]:
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = DIFF_RANGES[difficulty]
    matching = [p for p in data.get("pairs", []) if d_min <= p["d"] <= d_max]
    return random.Random(seed).sample(matching, n)


def patch_bake_lights_nosky() -> None:
    """Hide existing CameraReloc_* bake lights from primary rays."""
    import omni.usd
    from pxr import Sdf

    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        if prim.GetName() in ("CameraReloc_DomeLight", "CameraReloc_DistantLight",
                              "CameraReloc_PointLight"):
            attr = prim.GetAttribute("visibleInPrimaryRay")
            if not attr.IsValid():
                attr = prim.CreateAttribute(
                    "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
            attr.Set(False)


def apply_grey_background(rgb: np.ndarray, grey: int,
                          threshold: int = BLACK_THRESHOLD) -> np.ndarray:
    """Replace near-black backdrop pixels (sum < threshold) with grey."""
    out = rgb.astype(np.uint8).copy()
    mask = out.sum(axis=-1) < threshold
    out[mask] = (grey, grey, grey)
    return out


def write_poses(env, pairs, key):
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


def compose_grid(rows_imgs: list[list[np.ndarray]], grey_levels: list[float],
                 thumb: int, gutter: int, title: str) -> Image.Image:
    cols = len(rows_imgs[0])
    rows = len(rows_imgs)
    label_w = 100
    title_h = 28
    w = label_w + cols * thumb + (cols + 1) * gutter
    h = rows * thumb + (rows + 1) * gutter + title_h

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

    for r, (grey, imgs) in enumerate(zip(grey_levels, rows_imgs)):
        y = title_h + gutter + r * (thumb + gutter)
        draw.text((10, y + thumb // 2 - 8), f"grey={grey}",
                  fill=(0, 0, 0), font=font)
        for c, img in enumerate(imgs):
            x = label_w + gutter + c * (thumb + gutter)
            im = Image.fromarray(img.astype(np.uint8)).resize(
                (thumb, thumb), Image.LANCZOS)
            bg.paste(im, (x, y))
    return bg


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

    patch_bake_lights_nosky()
    write_poses(env, pairs, "goal")
    rgb = render_pass(env)

    env.close()

    rows: list[list[np.ndarray]] = []
    for grey in GREY_LEVELS:
        row = [apply_grey_background(rgb[i], grey) for i in range(args.n_tasks)]
        rows.append(row)
        print(f"[grey] composed row for grey={grey}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = compose_grid(
        rows, GREY_LEVELS, thumb=args.thumb, gutter=args.gutter,
        title=f"{args.scene_id} — bake lights + dim grey backdrop dome",
    )
    out = args.out_dir / f"grid_{args.scene_id}_grey_bg.png"
    grid.save(out)
    print(f"[SAVED] {out}  ({grid.size[0]}×{grid.size[1]})")

    app.close()


if __name__ == "__main__":
    main()
