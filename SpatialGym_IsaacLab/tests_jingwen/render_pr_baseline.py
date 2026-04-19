"""Render a grid of goal viewpoints for one dataset.

Single-process: launches Isaac Sim, resets the CameraRelocalization env once,
grabs the goal images filled in by the render-twice reset hook, composes a
PIL grid, and exits. Run once per dataset (Isaac Sim hangs when multiple
envs are created/destroyed in the same process, and the 3 lighting presets
cannot share a process anyway).

Output: ``<out-dir>/baseline_{dataset}.png`` — rows = scenes, cols = tasks.

Usage:
    /home/user/isaacsim/python.sh tests_jingwen/render_pr_baseline.py \\
        --dataset interioragent
    /home/user/isaacsim/python.sh tests_jingwen/render_pr_baseline.py \\
        --dataset internscenes-gen
    /home/user/isaacsim/python.sh tests_jingwen/render_pr_baseline.py \\
        --dataset scenesmith
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

DATASET_MANIFESTS = {
    "interioragent": "manifest_test_ia.json",
    "internscenes-gen": "manifest_test_intern.json",
    "scenesmith": "manifest_test_scenesmith.json",
}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True,
                    choices=sorted(DATASET_MANIFESTS.keys()))
parser.add_argument("--data-dir", type=str, default="/home/user/jingwen/Data")
parser.add_argument("--n-tasks", type=int, default=6,
                    help="Goal viewpoints per scene")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_pr_baseline"))
parser.add_argument("--thumb", type=int, default=256)
parser.add_argument("--gutter", type=int, default=8)
parser.add_argument("--camera-res", type=int, default=512)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import spatial_gym  # noqa: E402

_SG_NS = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NS:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402
from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (  # noqa: E402
    CameraRelocalizationEnvCfg,
)


def render_dataset(manifest_path: str) -> tuple[list[str], list[list[np.ndarray]]]:
    """Reset env once and return (scene_ids, rows[scene][task] of (H,W,3))."""
    scenes = json.loads(Path(manifest_path).read_text())["scenes"]
    scene_ids = [s["id"] for s in scenes]
    n_scenes = len(scenes)

    cfg = CameraRelocalizationEnvCfg()
    cfg.manifest = manifest_path
    cfg.difficulty = args.difficulty
    cfg.num_variations = n_scenes
    cfg.num_repeats = args.n_tasks
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraRelocalization-v0", cfg=cfg).unwrapped
    env.reset()

    goal = env._goal_images.cpu().numpy()  # (n_scenes*n_tasks, H, W, 3)
    env.close()

    rows: list[list[np.ndarray]] = []
    for s in range(n_scenes):
        rows.append([goal[s * args.n_tasks + t] for t in range(args.n_tasks)])
    return scene_ids, rows


def save_grid(label: str, rows: list[list[np.ndarray]], scene_ids: list[str],
              out_path: Path) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    label_w = 220
    title_h = 30
    row_h = args.thumb + args.gutter
    w = label_w + args.gutter + n_cols * (args.thumb + args.gutter)
    h = title_h + n_rows * row_h + args.gutter
    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    try:
        tfont = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        tfont = font = ImageFont.load_default()

    draw.text((args.gutter, 6),
              f"{label} — current PR baseline ({n_rows} scenes × {n_cols} goals)",
              fill=(0, 0, 0), font=tfont)
    for r, (sid, row) in enumerate(zip(scene_ids, rows)):
        y = title_h + r * row_h
        draw.text((8, y + args.thumb // 2 - 8), sid, fill=(0, 0, 0), font=font)
        for c, img in enumerate(row):
            x = label_w + args.gutter + c * (args.thumb + args.gutter)
            im = Image.fromarray(img.astype(np.uint8)).resize(
                (args.thumb, args.thumb), Image.LANCZOS)
            bg.paste(im, (x, y))
    bg.save(out_path)
    print(f"[saved] {out_path}")


def main() -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = str(Path(args.data_dir) / DATASET_MANIFESTS[args.dataset])
    print(f"\n{'='*60}\n[{args.dataset}] manifest={manifest_path}\n{'='*60}")
    scene_ids, rows = render_dataset(manifest_path)
    suffix = f"_{args.rendering_mode}" if getattr(args, "rendering_mode", None) else ""
    save_grid(args.dataset, rows, scene_ids,
              args.out_dir / f"baseline_{args.dataset}{suffix}.png")
    app.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
