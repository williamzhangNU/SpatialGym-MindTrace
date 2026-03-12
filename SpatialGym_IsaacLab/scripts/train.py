"""SpatialGym Training — GRPO training entry point (skeleton).

Usage:
    python scripts/train.py --task SpatialGym-MentalRotation-v0 env.num_variations=4 env.num_repeats=8
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SpatialGym GRPO Training")
parser.add_argument("--task", type=str, required=True, help="Gym ID (e.g. SpatialGym-MentalRotation-v0).")
parser.add_argument("--max_turns", type=int, default=10, help="Max interaction turns.")
parser.add_argument("--headless", action="store_true", default=True, help="Run headless.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym

import spatial_gym.environmental  # noqa: F401
import spatial_gym.figural  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config
from spatial_gym.core import OrchestratorCfg


# env.xxx overrides env_cfg fields
@hydra_task_config(args_cli.task, "random_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    """Run GRPO training loop (skeleton)."""
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.unwrapped.create_vlm_env()

    OrchestratorCfg(mode="train", max_turns=args_cli.max_turns)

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
