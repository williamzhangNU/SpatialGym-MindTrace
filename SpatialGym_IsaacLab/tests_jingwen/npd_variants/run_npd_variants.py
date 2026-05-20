"""NPD text-only ablation — eval entry script (mirrors ``scripts/evaluate.py``).

Adds ``--variant {v0,v1,v2}``:
  - ``v0`` uses the shipped ``NovelPathDiscoveryVLMEnv`` (baseline);
  - ``v1`` / ``v2`` wrap the env with the experimental ``TextDemoNPDVLMEnv``.

Everything else (hydra config resolution, orchestrator, trajectory logging) is
identical to ``evaluate.py``, so the output is readable by the standard HTML
tooling.

Experimental — lives under ``tests_jingwen/``, never shipped.

Usage (via run_npd_variants.sh, or directly):
    python run_npd_variants.py --task SpatialGym-NovelPathDiscovery-v0 \
        --agent random --variant v1 --headless --max_turns 25 \
        --save_trajectories --log_dir logs/ env.manifest=<...> env.difficulty=1
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# -- CLI (before any omni.* imports) --
parser = argparse.ArgumentParser(description="NPD text-only ablation eval")
parser.add_argument("--task", type=str, default="SpatialGym-NovelPathDiscovery-v0")
parser.add_argument("--agent", type=str, default="random", choices=["random", "api"])
parser.add_argument("--max_turns", type=int, default=25)
parser.add_argument("--variant", type=str, default="v0", choices=["v0", "v1", "v2"],
                    help="v0 = baseline; v1 = demo-text; v2 = pure-text.")
parser.add_argument("--save_trajectories", action="store_true", default=False)
parser.add_argument("--log_dir", type=str, default="logs/")
parser.add_argument("--log_image_envs", type=int, default=None)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- Post-launch imports --
import gymnasium as gym  # noqa: E402

import spatial_gym.environmental  # noqa: F401, E402 — register environmental tasks
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from spatial_gym.core import MultiTurnOrchestrator, OrchestratorCfg  # noqa: E402
from spatial_gym.core.agents import APIAgent, RandomProxyAgent  # noqa: E402
from spatial_gym.environmental.novel_path_discovery.novel_path_discovery_env_cfg import (  # noqa: E402
    NovelPathDiscoveryVLMEnvCfg,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_demo_vlmenv import TextDemoNPDVLMEnv  # noqa: E402


@hydra_task_config(args_cli.task, args_cli.agent + "_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    """Build env, (variant) VLM env, agent, orchestrator and run evaluation."""
    env = gym.make(args_cli.task, cfg=env_cfg)

    if args_cli.variant == "v0":
        vlm_env = env.unwrapped.create_vlm_env()
    else:
        vlm_env = TextDemoNPDVLMEnv(
            env.unwrapped, NovelPathDiscoveryVLMEnvCfg(), mode=args_cli.variant,
        )

    if args_cli.agent == "random":
        agent = RandomProxyAgent(agent_cfg, vlm_env)
    else:
        agent = APIAgent(agent_cfg)

    orch_cfg = OrchestratorCfg(
        max_turns=args_cli.max_turns,
        save_trajectories=args_cli.save_trajectories,
        log_dir=args_cli.log_dir,
        log_image_envs=args_cli.log_image_envs,
    )
    results = MultiTurnOrchestrator(orch_cfg, vlm_env, agent).run()

    print(f"[RESULTS] variant={args_cli.variant} "
          f"avg_reward={results['avg_reward']:.4f} "
          f"success_rate={results['success_rate']:.4f}")
    if "run_dir" in results:
        print(f"[RESULTS] run_dir: {results['run_dir']}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        simulation_app.close()
