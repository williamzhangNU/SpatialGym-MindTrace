"""SpatialGym Evaluation — run VLM agent on spatial reasoning tasks.

Usage:
    python scripts/evaluate.py --task mental_rotation --agent random --num_variations 2 --num_repeats 4
"""

import argparse

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
TASK_REGISTRY = {
    "mental_rotation": "SpatialGym-MentalRotation-v0",
    "novel_path_discovery": "SpatialGym-NovelPathDiscovery-v0",
}

parser = argparse.ArgumentParser(description="SpatialGym Evaluation")
parser.add_argument("--task", type=str, required=True, choices=list(TASK_REGISTRY.keys()), help="Task name.")
parser.add_argument("--agent", type=str, default="random", choices=["random", "api"], help="Agent type.")
parser.add_argument("--num_variations", type=int, default=1, help="K: number of scene variations.")
parser.add_argument("--num_repeats", type=int, default=1, help="B: repeats per variation.")
parser.add_argument("--max_turns", type=int, default=10, help="Max interaction turns.")
parser.add_argument("--headless", action="store_true", default=False, help="Run headless.")
# API agent options
parser.add_argument("--api_base_url", type=str, default="http://localhost:8000/v1", help="API base URL.")
parser.add_argument("--api_model", type=str, default="gpt-4o", help="API model name.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym

import spatial_gym.figural  # noqa: F401 — register figural tasks
import spatial_gym.environmental  # noqa: F401 — register environmental tasks
from spatial_gym.core import MultiTurnOrchestrator, OrchestratorCfg
from spatial_gym.core.agents import APIAgent, APIAgentCfg, RandomAgentCfg, RandomProxyAgent


def main() -> None:
    """Build env, wrapper, agent, orchestrator and run evaluation."""
    gym_id = TASK_REGISTRY[args_cli.task]

    # Build env via gym
    env = gym.make(gym_id, cfg=None)  # uses registered default cfg
    unwrapped = env.unwrapped

    # Override K×B if specified
    if args_cli.num_variations > 1 or args_cli.num_repeats > 1:
        unwrapped.cfg.num_variations = args_cli.num_variations
        unwrapped.cfg.num_repeats = args_cli.num_repeats

    # Env wrapper (factory pattern — no task-specific imports needed)
    env_wrapper = unwrapped.create_wrapper()

    # Agent
    if args_cli.agent == "random":
        agent = RandomProxyAgent(RandomAgentCfg(), env_wrapper)
    else:
        agent = APIAgent(APIAgentCfg(base_url=args_cli.api_base_url, model=args_cli.api_model))

    # Orchestrator
    orch_cfg = OrchestratorCfg(mode="eval", max_turns=args_cli.max_turns)
    orchestrator = MultiTurnOrchestrator(orch_cfg, env_wrapper, agent)

    # Run
    results = orchestrator.run()
    print(f"[RESULTS] SGS Score: {results['sgs_score']:.4f}")
    print(f"[RESULTS] Epistemic Ratio: {results['epistemic_ratio']:.4f}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        simulation_app.close()
