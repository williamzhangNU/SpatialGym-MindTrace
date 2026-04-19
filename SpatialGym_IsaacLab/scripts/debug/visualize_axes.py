"""Visualize coordinate axes (X=red, Y=blue, Z=yellow) on an object.

Usage:
    python scripts/debug/visualize_axes.py
    python scripts/debug/visualize_axes.py --usd /path/to/asset.usd
    python scripts/debug/visualize_axes.py --pos 1.0 0.5 0.2 --quat 0.707 0.0 0.707 0.0
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Axis-arrow debug visualizer.")
parser.add_argument("--usd", type=str, default=None, help="Path to a USD asset (omit for cube).")
parser.add_argument("--pos", type=float, nargs=3, default=[0.0, 0.0, 0.5], metavar=("X", "Y", "Z"))
parser.add_argument("--quat", type=float, nargs=4, default=[1.0, 0.0, 0.0, 0.0], metavar=("W", "X", "Y", "Z"))
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument("--arrow-len", type=float, default=0.6, help="Arrow shaft length (m).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext

from spatial_gym.core.utils.visualization import compute_axes_poses, create_axes_markers


def main() -> None:
    pos = tuple(args_cli.pos)
    quat = tuple(args_cli.quat)

    sim = SimulationContext(SimulationCfg(dt=0.016, gravity=(0.0, 0.0, -9.81)))
    sim.set_camera_view(eye=[2.0, 2.0, 1.8], target=list(pos))

    # Spawn ground, light, object
    sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 1.0)).func(
        "/World/Light", sim_utils.DomeLightCfg())

    if args_cli.usd is not None:
        obj_cfg = sim_utils.UsdFileCfg(usd_path=args_cli.usd, scale=(args_cli.scale,) * 3)
    else:
        obj_cfg = sim_utils.CuboidCfg(
            size=(args_cli.scale * 0.5,) * 3,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55), metallic=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        )
    obj_cfg.func("/World/Object", obj_cfg, translation=pos, orientation=quat)

    markers = create_axes_markers(arrow_length=args_cli.arrow_len)
    sim.reset()

    pos_t = torch.tensor(pos, dtype=torch.float32)
    quat_t = torch.tensor(quat, dtype=torch.float32)
    translations, quats, indices = compute_axes_poses(pos_t, orientation=quat_t)

    while simulation_app.is_running():
        markers.visualize(translations, quats, marker_indices=indices)
        sim.render()


if __name__ == "__main__":
    main()
    simulation_app.close()
