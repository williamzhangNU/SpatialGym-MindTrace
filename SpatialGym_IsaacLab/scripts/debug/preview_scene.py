"""Preview any InteractiveSceneCfg in the Isaac Sim viewer.

Usage:
    python scripts/debug/preview_scene.py --enable_cameras --scene spatial_gym.figural.scenes.StudioBoothSceneCfg
    python scripts/debug/preview_scene.py --enable_cameras --scene spatial_gym.figural.scenes.GridSceneCfg --num-envs 4
    python scripts/debug/preview_scene.py --enable_cameras --scene spatial_gym.figural.scenes.StudioBoothSceneCfg --eye 0 0 5
"""
from __future__ import annotations

import argparse
import importlib

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Preview a SpatialGym scene config.")
parser.add_argument("--scene", type=str, required=True,
                    help="Dotted path, e.g. 'spatial_gym.figural.scenes.StudioBoothSceneCfg'.")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--env-spacing", type=float, default=4.0)
parser.add_argument("--eye", type=float, nargs=3, default=[3.0, -3.0, 3.0], metavar=("X", "Y", "Z"))
parser.add_argument("--lookat", type=float, nargs=3, default=[0.0, 0.0, 0.5], metavar=("X", "Y", "Z"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
from spatial_gym.core.utils.preview import preview_scene


def main() -> None:
    mod_path, cls_name = args_cli.scene.rsplit(".", 1)
    SceneCfg = getattr(importlib.import_module(mod_path), cls_name)

    preview_scene(
        SceneCfg(num_envs=args_cli.num_envs, env_spacing=args_cli.env_spacing),
        eye=tuple(args_cli.eye),
        lookat=tuple(args_cli.lookat),
    )


if __name__ == "__main__":
    main()
    simulation_app.close()
