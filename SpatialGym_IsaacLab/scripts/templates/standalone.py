"""Standalone Isaac Lab script template.

Usage:
    python scripts/templates/standalone.py
    python scripts/templates/standalone.py --headless
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

# -- CLI (must precede any omni.* imports) --
parser = argparse.ArgumentParser(description="Standalone Isaac Lab script.")
parser.add_argument("--dt", type=float, default=0.016, help="Simulation timestep (s).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext


def setup_scene(sim: SimulationContext) -> None:
    """Spawn scene assets (called before sim.reset())."""
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 1.0)).func(
        "/World/Light", sim_utils.DomeLightCfg()
    )
    # TODO: add your assets here


def post_reset(sim: SimulationContext) -> None:
    """One-time setup after sim.reset() (read initial state, set camera, etc.)."""
    pass


def step(sim: SimulationContext) -> None:
    """Per-frame logic (update markers, apply control, read sensors, etc.)."""
    pass


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=args_cli.dt))
    setup_scene(sim)
    sim.reset()
    post_reset(sim)

    while simulation_app.is_running():
        step(sim)
        sim.render()   # render only — replace with sim.step() to advance physics


if __name__ == "__main__":
    main()
    simulation_app.close()
