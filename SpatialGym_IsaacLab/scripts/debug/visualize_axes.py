"""Visualize coordinate axes (X=red, Y=blue, Z=yellow) on an object.

Loads a USD asset or spawns a primitive cube, then draws three arrow markers
aligned with the object's local axes at its origin.

Usage:
    # Spawn a default cube at the origin
    python scripts/debug/visualize_axes.py

    # Load a USD asset
    python scripts/debug/visualize_axes.py --usd /path/to/asset.usd

    # Position and orient the object
    python scripts/debug/visualize_axes.py --pos 1.0 0.5 0.2 --quat 0.707 0.0 0.707 0.0

    # Headless
    python scripts/debug/visualize_axes.py --headless
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

# -- CLI (must precede any omni.* imports) --
parser = argparse.ArgumentParser(description="Axis-arrow debug visualizer.")
parser.add_argument("--usd", type=str, default=None, help="Path to a USD asset (omit for cube).")
parser.add_argument("--pos", type=float, nargs=3, default=[0.0, 0.0, 0.5],
                    metavar=("X", "Y", "Z"), help="Object position in world frame.")
parser.add_argument("--quat", type=float, nargs=4, default=[1.0, 0.0, 0.0, 0.0],
                    metavar=("W", "X", "Y", "Z"), help="Object orientation as quaternion (w,x,y,z).")
parser.add_argument("--scale", type=float, default=1.0, help="Uniform scale for the object.")
parser.add_argument("--arrow_len", type=float, default=0.6, help="Arrow shaft length (meters).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext

from spatial_gym.core.utils.visualization import compute_axes_poses, create_axes_markers


def setup_scene(usd_path: str | None, pos: tuple[float, ...],
                quat: tuple[float, ...], scale: float) -> None:
    """Spawn ground plane, light, and the target object."""
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 1.0)).func(
        "/World/Light", sim_utils.DomeLightCfg())

    if usd_path is not None:
        obj_cfg = sim_utils.UsdFileCfg(usd_path=usd_path, scale=(scale,) * 3)
    else:
        obj_cfg = sim_utils.CuboidCfg(
            size=(scale * 0.5,) * 3,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55), metallic=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        )
    obj_cfg.func("/World/Object", obj_cfg, translation=pos, orientation=quat)


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=0.016, gravity=(0.0, 0.0, -9.81)))
    sim.set_camera_view(eye=[2.0, 2.0, 1.8], target=list(args_cli.pos))

    setup_scene(args_cli.usd, tuple(args_cli.pos), tuple(args_cli.quat), args_cli.scale)
    markers = create_axes_markers(arrow_length=args_cli.arrow_len)
    sim.reset()

    pos = torch.tensor(args_cli.pos, dtype=torch.float32)
    quat = torch.tensor(args_cli.quat, dtype=torch.float32)
    translations, quats, indices = compute_axes_poses(pos, quat, args_cli.arrow_len)

    print("[INFO] Scene ready. Axes: X=red, Y=blue, Z=yellow. Close the window to exit.")
    while simulation_app.is_running():
        markers.visualize(translations, quats, marker_indices=indices)
        sim.render()


if __name__ == "__main__":
    main()
    simulation_app.close()
