"""SpatialGym GRPO training entry — VLM policy on spatial reasoning tasks.

Usage::

    python scripts/verl/train_grpo.py --train_config grpo_mental_rotation --headless
    python scripts/verl/train_grpo.py --train_config grpo_mental_rotation \\
        env.num_repeats=8 actor_rollout_ref.actor.optim.lr=2.0e-6

CLI overrides are Hydra-native dotlist (``key=value``):

* ``env.<field>=...``                   → patches the task's EnvCfg dataclass
* ``train.<field>=...``                 → reward / max_turns
* ``actor_rollout_ref.<...> / algorithm.<...> / data.<...> / trainer.<...>`` → verl side
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SpatialGym GRPO Training")
parser.add_argument(
    "--train_config", type=str, default="grpo_mental_rotation",
    help="Hydra config name under SpatialGym_RLTraining/configs/ (no .yaml suffix).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# VLM rollouts need rendered cameras even when --headless.
args_cli.enable_cameras = True
# AppLauncher forwards leftover sys.argv to Omniverse Kit; Hydra overrides
# would crash Kit's strict argparse.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import spatial_gym.environmental  # noqa: F401, E402 — register environmental tasks
import spatial_gym.figural  # noqa: F401, E402 — register figural tasks
from spatial_gym.train.hydra_decorator import hydra_train_config  # noqa: E402
from spatial_gym.train.verl_runner import main as run_training  # noqa: E402


@hydra_train_config(config_name=args_cli.train_config)
def main(cfg) -> None:
    run_training(cfg.task_id, cfg)


if __name__ == "__main__":
    import os, traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)

