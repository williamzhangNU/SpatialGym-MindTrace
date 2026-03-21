"""SpatialGym Evaluation — run VLM agent on spatial reasoning tasks.

Usage:
    python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless
    python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent api env.num_variations=4 agent.model=gpt-4o
    python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless --save_trajectories --log_image_envs 2
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
parser = argparse.ArgumentParser(description="SpatialGym Evaluation")

# Task & agent
task_group = parser.add_argument_group("Task")
task_group.add_argument("--task", type=str, required=True, help="Gym ID (e.g. SpatialGym-MentalRotation-v0).")
task_group.add_argument("--agent", type=str, default="random", choices=["random", "api"], help="Agent type.")
task_group.add_argument("--max_turns", type=int, default=10, help="Max interaction turns.")

# Logging
log_group = parser.add_argument_group("Logging")
log_group.add_argument("--save_trajectories", action="store_true", default=False, help="Save interaction logs.")
log_group.add_argument("--log_dir", type=str, default="logs/", help="Directory for trajectory logs.")
log_group.add_argument("--log_image_envs", type=int, default=None, help="Save images for first N envs only (default: all).")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Cameras are needed for rendering observations for VLM agents
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym

import spatial_gym.environmental  # noqa: F401 — register environmental tasks
import spatial_gym.figural  # noqa: F401 — register figural tasks
from isaaclab_tasks.utils.hydra import hydra_task_config
from spatial_gym.core import MultiTurnOrchestrator, OrchestratorCfg
from spatial_gym.core.agents import APIAgent, RandomProxyAgent


# env.xxx overrides env_cfg fields, agent.xxx overrides agent_cfg fields
@hydra_task_config(args_cli.task, args_cli.agent + "_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    """Build env, VLM env, agent, orchestrator and run evaluation."""
    env = gym.make(args_cli.task, cfg=env_cfg)
    vlm_env = env.unwrapped.create_vlm_env()

    if args_cli.agent == "random":
        agent = RandomProxyAgent(agent_cfg, vlm_env)
    else:
        agent = APIAgent(agent_cfg)

    orch_cfg = OrchestratorCfg(
        mode="eval",
        max_turns=args_cli.max_turns,
        save_trajectories=args_cli.save_trajectories,
        log_dir=args_cli.log_dir,
        log_image_envs=args_cli.log_image_envs,
    )
    results = MultiTurnOrchestrator(orch_cfg, vlm_env, agent).run()

    print(f"[RESULTS] Avg Reward: {results['avg_reward']:.4f}")
    print(f"[RESULTS] Success Rate: {results['success_rate']:.4f}")
    if "run_dir" in results:
        print(f"[RESULTS] Trajectories saved to: {results['run_dir']}")

    if not args_cli.headless:
        print("[INFO] GUI interactive mode. Close window to exit.")
        while simulation_app.is_running():
            simulation_app.update()
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        simulation_app.close()
