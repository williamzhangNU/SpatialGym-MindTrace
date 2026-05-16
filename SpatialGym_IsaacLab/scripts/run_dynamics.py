"""SpatialGym dynamics evaluation entry — form-agnostic (FD-MC, ID-MC, ...).

The wrapper stack (sim cfg + sim env + VLM cfg + VLM env) is resolved per task
through the gym-registry kwargs ``dyn_cfg_entry_point`` / ``dyn_env_entry_point``
/ ``vlm_cfg_entry_point`` / ``vlm_env_entry_point``, so this script needs zero
form-specific imports.

Usage:
    python scripts/run_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless
    python scripts/run_dynamics.py --task SpatialGym-MentalRotation-ID-MC-v0 --agent api \
        env.num_variations=4 agent.model=gpt-4o --num_distractors 3 --path_length 1 3
"""

import argparse
import importlib
import sys

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
parser = argparse.ArgumentParser(description="SpatialGym Dynamics Evaluation")

task_group = parser.add_argument_group("Task")
task_group.add_argument("--task", type=str, required=True, help="Gym ID (e.g. SpatialGym-MentalRotation-FD-MC-v0).")
task_group.add_argument("--agent", type=str, default="random", choices=["random", "api"], help="Agent type.")

dyn_group = parser.add_argument_group("Dynamics")
dyn_group.add_argument("--num_distractors", type=int, default=3, help="Distractors per question (default: 3).")
dyn_group.add_argument(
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
from spatial_gym.core import MultiTurnOrchestrator, OrchestratorCfg
from spatial_gym.core.agents import APIAgent, RandomProxyAgent

_DYN_ENTRY_KEYS: tuple[str, ...] = (
    "task_graph_entry_point",
    "dyn_cfg_entry_point",
    "dyn_env_entry_point",
    "vlm_cfg_entry_point",
    "vlm_env_entry_point",
)


def _import_attr(entry: str) -> type:
    """Import ``module:attr`` from a gym-registry entry-point string."""
    mod_name, attr = entry.split(":")
    return getattr(importlib.import_module(mod_name), attr)


def _resolve_dyn_entry_points(task_id: str) -> dict[str, type]:
    """Resolve the 5 dynamics entry-point classes from the task's gym spec."""
    spec_kwargs = gym.spec(task_id).kwargs
    for key in _DYN_ENTRY_KEYS:
        if key not in spec_kwargs:
            raise KeyError(
                f"Task '{task_id}' is missing '{key}' in its gym.register kwargs — "
                "this task is not opted-in for the dynamics wrapper stack."
            )
    return {key: _import_attr(spec_kwargs[key]) for key in _DYN_ENTRY_KEYS}


# env.xxx overrides env_cfg fields, agent.xxx overrides agent_cfg fields
@hydra_task_config(args_cli.task, args_cli.agent + "_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    """Build the dynamics wrapper stack and run the orchestrator."""
    entries = _resolve_dyn_entry_points(args_cli.task)
    TaskGraphCls = entries["task_graph_entry_point"]
    DynCfgCls = entries["dyn_cfg_entry_point"]
    DynEnvCls = entries["dyn_env_entry_point"]
    VLMCfgCls = entries["vlm_cfg_entry_point"]
    VLMEnvCls = entries["vlm_env_entry_point"]

    env = gym.make(args_cli.task, cfg=env_cfg)
    base_env = env.unwrapped

    # Pass CLI overrides through the constructor so ``__post_init__`` runs 
    dyn_cfg = DynCfgCls(path_length_range=tuple(args_cli.path_length))
    dyn_cfg.sampler_cfg.num_distractors = args_cli.num_distractors

    task_graph = TaskGraphCls(base_env)
    dyn_env = DynEnvCls(base_env, task_graph, dyn_cfg)
    vlm_env = VLMEnvCls(dyn_env, VLMCfgCls())

    if args_cli.agent == "random":
        agent = RandomProxyAgent(agent_cfg, vlm_env)
    else:
        agent = APIAgent(agent_cfg)

    orch_cfg = OrchestratorCfg(
        max_turns=1,  # All MC forms are single-turn.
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
