"""SpatialGym Forward-Dynamics + Multiple-Choice evaluation.

Single-turn MCQ over (state, action) graphs. "MC" = multiple-choice; future
forms (free-form, inverse) plug in as sibling wrappers.

Usage:
    python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless
    python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent api \
        env.num_variations=4 agent.model=gpt-4o --num_distractors 3
"""

import argparse
import importlib
import sys

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
parser = argparse.ArgumentParser(description="SpatialGym Forward-Dynamics + MC Evaluation")

task_group = parser.add_argument_group("Task")
task_group.add_argument("--task", type=str, required=True, help="Gym ID (e.g. SpatialGym-MentalRotation-FD-MC-v0).")
task_group.add_argument("--agent", type=str, default="random", choices=["random", "api"], help="Agent type.")

fd_group = parser.add_argument_group("Forward Dynamics")
fd_group.add_argument("--num_distractors", type=int, default=3, help="Distractors per question (default: 3).")
fd_group.add_argument(
    "--path_length", type=int, nargs=2, metavar=("MIN", "MAX"), default=(1, 1),
    help="Inclusive range for action-path length per env (default: 1 1).",
)

log_group = parser.add_argument_group("Logging")
log_group.add_argument("--save_trajectories", action="store_true", default=False, help="Save interaction logs.")
log_group.add_argument("--log_dir", type=str, default="logs/", help="Directory for trajectory logs.")
log_group.add_argument("--log_image_envs", type=int, default=None, help="Save images for first N envs only (default: all).")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True  # cameras are needed for VLM observations
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym

import spatial_gym.environmental  # noqa: F401 — register environmental tasks
import spatial_gym.figural  # noqa: F401 — register figural tasks
from isaaclab_tasks.utils.hydra import hydra_task_config
from spatial_gym.core import (
    ForwardDynamicsMCEnv,
    MultiTurnOrchestrator,
    OrchestratorCfg,
    VLMForwardDynamicsMCEnv,
)
from spatial_gym.core.agents import APIAgent, RandomProxyAgent


def _import_attr(entry: str) -> type:
    """Import ``module:attr`` from a gym-registry entry-point string."""
    mod_name, attr = entry.split(":")
    return getattr(importlib.import_module(mod_name), attr)


def _resolve_fd_kwargs(task_id: str) -> tuple[type, type, type]:
    """Resolve task graph class, FD-MC cfg class, VLM FD-MC cfg class from gym spec."""
    spec_kwargs = gym.spec(task_id).kwargs
    for key in ("task_graph_entry_point", "fd_cfg_entry_point", "vlm_cfg_entry_point"):
        if key not in spec_kwargs:
            raise KeyError(
                f"Task '{task_id}' is missing '{key}' in its gym.register kwargs — "
                "this task is not opted-in for Forward Dynamics."
            )
    return (
        _import_attr(spec_kwargs["task_graph_entry_point"]),
        _import_attr(spec_kwargs["fd_cfg_entry_point"]),
        _import_attr(spec_kwargs["vlm_cfg_entry_point"]),
    )


# env.xxx overrides env_cfg fields, agent.xxx overrides agent_cfg fields
@hydra_task_config(args_cli.task, args_cli.agent + "_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    """Build the FD-MC wrapper stack and run single-turn MCQ evaluation."""
    TaskGraphCls, FDCfgCls, VLMCfgCls = _resolve_fd_kwargs(args_cli.task)

    env = gym.make(args_cli.task, cfg=env_cfg)
    base_env = env.unwrapped

    fd_cfg = FDCfgCls()
    fd_cfg.sampler_cfg.num_distractors = args_cli.num_distractors
    fd_cfg.path_length_range = tuple(args_cli.path_length)

    task_graph = TaskGraphCls(base_env)
    dyn_env = ForwardDynamicsMCEnv(base_env, task_graph, fd_cfg)
    vlm_env = VLMForwardDynamicsMCEnv(dyn_env, VLMCfgCls())

    if args_cli.agent == "random":
        agent = RandomProxyAgent(agent_cfg, vlm_env)
    else:
        agent = APIAgent(agent_cfg)

    orch_cfg = OrchestratorCfg(
        max_turns=1,  # FD is single-turn MCQ
        save_trajectories=args_cli.save_trajectories,
        log_dir=args_cli.log_dir,
        log_image_envs=args_cli.log_image_envs,
    )
    results = MultiTurnOrchestrator(orch_cfg, vlm_env, agent).run()

    print(f"[RESULTS] Avg Reward: {results['avg_reward']:.4f}")
    print(f"[RESULTS] Success Rate: {results['success_rate']:.4f}")
    if "n_invalid_envs" in results:
        print(f"[RESULTS] Invalid envs (dropped): {int(results['n_invalid_envs'])}")
    for k, v in results.items():
        if k.startswith("acc_"):
            print(f"[RESULTS] {k}: {v:.4f}")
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
