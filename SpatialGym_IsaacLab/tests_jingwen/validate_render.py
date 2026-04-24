"""Render init + goal for one scene using the SceneCfg-lit env.

Must be a separate Python process from ``validate_preprocess.py`` because
preprocess imports ``pxr`` which conflicts with Isaac Sim's bundled USD.

Reads ``logs/validate_pipeline/<dataset>/<scene_slug>/pair_info.json``
(produced by ``validate_preprocess.py``) for the scene to render, resets
the ``CameraRelocalization`` env once at difficulty=1, and saves
``init.png`` + ``goal.png`` next to the pair info.

Usage:
    /home/user/isaacsim/python.sh tests_jingwen/validate_render.py \\
        --dataset interioragent --scene-index 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

DATASETS = ("interioragent", "internscenes-gen", "scenesmith")

DATASET_MANIFESTS = {
    "interioragent": "manifest_test_ia.json",
    "internscenes-gen": "manifest_test_intern.json",
    "scenesmith": "manifest_test_scenesmith.json",
}


def scene_slug(index: int, scene_id: str) -> str:
    safe = scene_id.replace("/", "_")
    return f"{index:02d}_{safe}"


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, choices=DATASETS)
parser.add_argument("--scene-index", type=int, default=0)
parser.add_argument("--data-dir", type=Path, default=Path("/home/user/jingwen/Data"))
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/validate_pipeline"))
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--camera-res", type=int, default=256)
parser.add_argument("--seed", type=int, default=42)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

manifest_path = args.data_dir / DATASET_MANIFESTS[args.dataset]
scenes = json.loads(manifest_path.read_text())["scenes"]
scene_entry = dict(scenes[args.scene_index])
slug = scene_slug(args.scene_index, scene_entry["id"])
out_root = args.out_dir / args.dataset / slug
info_path = out_root / "pair_info.json"
info = json.loads(info_path.read_text())

# The manifest ships relative USD paths resolved against the manifest
# directory; mirror that by pre-resolving here so the env sees an
# absolute path regardless of where this one-scene manifest lives.
scene_entry["usd"] = str((args.data_dir / scene_entry["usd"]).resolve())
print(f"[render] dataset={args.dataset} scene={info['scene_id']} "
      f"index={args.scene_index}")

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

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

one_scene_manifest = out_root / "one_scene_manifest.json"
one_scene_manifest.write_text(json.dumps({"scenes": [scene_entry]}))

cfg = CameraRelocalizationEnvCfg()
cfg.manifest = str(one_scene_manifest)
cfg.difficulty = args.difficulty
cfg.num_variations = 1
cfg.num_repeats = 1
cfg.camera_width = args.camera_res
cfg.camera_height = args.camera_res
cfg.seed = args.seed

import sys  # noqa: E402

try:
    env = gym.make("SpatialGym-CameraRelocalization-v0", cfg=cfg).unwrapped
    env.reset()

    goal_rgb = env._goal_images[0].cpu().numpy()
    init_rgb = env.scene["camera"].data.output["rgb"][0, ..., :3].cpu().numpy()

    rendered_pair = {
        "init_ix_iy_yaw": [int(env._pos_idx[0, 0].item()),
                            int(env._pos_idx[0, 1].item()),
                            int(env._yaw_idx[0].item())],
        "goal_ix_iy_yaw": [int(env._goal_pos_idx[0, 0].item()),
                            int(env._goal_pos_idx[0, 1].item()),
                            int(env._goal_yaw_idx[0].item())],
        "bfs_distance": int(env._bfs_distance[0].item()),
    }
    env.close()
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"[render] FAILED: {e}")
    sys.exit(1)


def _save(arr: np.ndarray, path: Path) -> None:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


_save(goal_rgb, out_root / "goal.png")
_save(init_rgb, out_root / "init.png")


def _annotate_walkable_grid(png_path: Path, walkable_json: Path, pair: dict) -> None:
    """Overlay init (green) + goal (red) markers with yaw arrows on the grid PNG.

    Uses the same ``scale=10``, ``pad=2``, and ``(cx, cy) → pixel`` mapping as
    ``walkable_grid.render.render_walkable_png`` so markers align with cells.
    """
    wc = json.loads(walkable_json.read_text())
    cells = [tuple(c) for c in wc.get("cells", [])]
    cells += [tuple(c) for c in wc.get("room_cells", [])]
    if not cells:
        return
    ix_min = min(c[0] for c in cells)
    iy_max = max(c[1] for c in cells)
    scale, pad = 10, 2

    # Direction unit vectors per yaw_idx: E, N, W, S (matches constants.FORWARD_DX/DY).
    # Image y axis is flipped (cy increases downward in pixel space), so dy negated.
    dir_dxdy = [(1, 0), (0, -1), (-1, 0), (0, 1)]

    def _cell_to_px(cx: int, cy: int) -> tuple[int, int]:
        return (cx - ix_min + pad) * scale, (iy_max - cy + pad) * scale

    img = Image.open(png_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for role, color in (("init_ix_iy_yaw", (0, 220, 0)), ("goal_ix_iy_yaw", (220, 0, 0))):
        cx, cy, yaw = pair[role]
        px, py = _cell_to_px(cx, cy)
        # Outer box — 1-cell rectangle outline
        draw.rectangle([px, py, px + scale - 1, py + scale - 1], outline=color, width=2)
        # Yaw arrow from cell center extending 1.5 cells in facing direction
        cxp, cyp = px + scale // 2, py + scale // 2
        dx, dy = dir_dxdy[yaw]
        tip = (cxp + int(dx * scale * 1.5), cyp + int(dy * scale * 1.5))
        draw.line([cxp, cyp, *tip], fill=color, width=2)
        # Label
        draw.text((px + scale + 2, py - 2), role[0].upper(), fill=color)

    # Legend line at bottom-right
    lw, lh = img.size
    draw.rectangle([lw - 110, lh - 28, lw - 95, lh - 18], outline=(0, 220, 0), width=2)
    draw.text((lw - 90, lh - 28), "init", fill=(0, 220, 0))
    draw.rectangle([lw - 55, lh - 28, lw - 40, lh - 18], outline=(220, 0, 0), width=2)
    draw.text((lw - 35, lh - 28), "goal", fill=(220, 0, 0))

    img.save(png_path)


_annotate_walkable_grid(
    out_root / "walkable_grid.png",
    Path(info["scene_entry"]["walkable_cells"]),
    rendered_pair,
)

info["rendered_pair"] = rendered_pair
info_path.write_text(json.dumps(info, indent=2))
print(f"[render] saved init.png + goal.png + annotated walkable_grid.png to {out_root}")
print(f"[render] DONE")
