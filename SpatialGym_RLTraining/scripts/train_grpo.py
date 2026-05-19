"""SpatialGym GRPO training — VLM policy on spatial reasoning tasks.

Usage::

    python scripts/train_grpo.py --task SpatialGym-MentalRotation-v0 --headless
    python scripts/train_grpo.py --task SpatialGym-MentalRotation-v0 \\
        --train_config grpo_mental_rotation \\
        env.num_repeats=8 train.reward.w_step=0.05 actor.optim.lr=2.0e-6

CLI override semantics (resolved by ``hydra_train_config``):

* ``env.<field>=...``    → applied to the task's EnvCfg dataclass
* ``train.<field>=...``  → collector / reward shaping knobs
* ``actor.<...> / rollout.<...> / trainer.<...>`` → verl-side config
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
parser = argparse.ArgumentParser(description="SpatialGym GRPO Training")
parser.add_argument("--task", type=str, required=True, help="Gym ID (e.g. SpatialGym-MentalRotation-v0).")
parser.add_argument(
    "--train_config", type=str, default="grpo_mental_rotation",
    help="Hydra config under SpatialGym_RLTraining/configs/ (no .yaml suffix).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# VLM rollouts need rendered cameras even when headless.
args_cli.enable_cameras = True
# AppLauncher forwards leftover sys.argv to Omniverse Kit; hydra overrides
# would crash Kit's strict argparse.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import spatial_gym.environmental  # noqa: F401 — register environmental tasks
import spatial_gym.figural  # noqa: F401 — register figural tasks
from spatial_gym.train.hydra_decorator import hydra_train_config
from spatial_gym.train.verl_runner import main as run_training


@hydra_train_config(config_name=args_cli.train_config)
def main(cfg) -> None:
    run_training(args_cli.task, cfg)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
