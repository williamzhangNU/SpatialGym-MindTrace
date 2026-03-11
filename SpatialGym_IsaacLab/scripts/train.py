"""SpatialGym Training — GRPO training entry point (skeleton).

Usage:
    python scripts/train.py --task mental_rotation --num_variations 4 --num_repeats 8
"""

import argparse

from isaaclab.app import AppLauncher

TASK_REGISTRY = {
    "mental_rotation": "SpatialGym-MentalRotation-v0",
    "novel_path_discovery": "SpatialGym-NovelPathDiscovery-v0",
}

parser = argparse.ArgumentParser(description="SpatialGym GRPO Training")
parser.add_argument("--task", type=str, required=True, choices=list(TASK_REGISTRY.keys()), help="Task name.")
parser.add_argument("--num_variations", type=int, default=4, help="K: number of scene variations.")
parser.add_argument("--num_repeats", type=int, default=8, help="B: repeats per variation.")
parser.add_argument("--max_turns", type=int, default=10, help="Max interaction turns.")
parser.add_argument("--headless", action="store_true", default=True, help="Run headless.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym

import spatial_gym.figural  # noqa: F401
import spatial_gym.environmental  # noqa: F401
from spatial_gym.core import MultiTurnOrchestrator, OrchestratorCfg


def main() -> None:
    """Run GRPO training loop (skeleton)."""
    gym_id = TASK_REGISTRY[args_cli.task]
    env = gym.make(gym_id, cfg=None)
    unwrapped = env.unwrapped
    wrapper = unwrapped.create_wrapper()

    orch_cfg = OrchestratorCfg(mode="train", max_turns=args_cli.max_turns)

    # TODO: build GRPO agent, training loop
    print("[INFO] Training not yet implemented. Use evaluate.py for evaluation.")

    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        simulation_app.close()
