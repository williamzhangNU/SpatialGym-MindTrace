"""Render init + goal for one scene using the SceneCfg-lit env.

Must be a separate Python process from ``validate_preprocess.py`` because
preprocess imports ``pxr`` which conflicts with Isaac Sim's bundled USD.

Reads ``logs/validate_pipeline/<dataset>/pair_info.json`` (produced by
``validate_preprocess.py``) for the scene to render, resets the
``CameraRelocalization`` env once at difficulty=1, and saves
``init.png`` + ``goal.png`` next to the pair info.

Usage:
    /home/user/isaacsim/python.sh tests_jingwen/validate_render.py \\
        --dataset interioragent
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

DATASETS = ("interioragent", "internscenes-gen", "scenesmith")

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, choices=DATASETS)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/validate_pipeline"))
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--seed", type=int, default=42)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

out_root = args.out_dir / args.dataset
info_path = out_root / "pair_info.json"
info = json.loads(info_path.read_text())
scene_entry = dict(info["scene_entry"])
# The manifest ships relative USD paths resolved against the manifest
# directory; mirror that by pre-resolving here so the env sees an
# absolute path regardless of where this one-scene manifest lives.
data_dir = Path("/home/user/jingwen/Data")
scene_entry["usd"] = str((data_dir / scene_entry["usd"]).resolve())
print(f"[render] dataset={args.dataset} scene={info['scene_id']}")

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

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

info["rendered_pair"] = rendered_pair
info_path.write_text(json.dumps(info, indent=2))
print(f"[render] saved init.png + goal.png to {out_root}")
print(f"[render] DONE")
