"""Per-task smoke test — one task, end-to-end, random agent.

Three linear phases under one `gym.make`:

1. **NOOP guard** — action index 0 must leave task-specific state intact.
2. **Random rollout** — ``--num_steps`` random text actions; flag any success
   (random play shouldn't solve any of the four figural tasks in 5 steps).
3. **Final reset** — exercises the second-reset path.

Run inside the same conda env as ``evaluate.py``. See ``run_smoke.sh`` to
iterate over every figural task in fresh processes.

Usage:
    python tests/smoke_test.py --task SpatialGym-MentalRotation-v0 --headless
    python tests/smoke_test.py --task SpatialGym-ActiveClosure-v0 --headless \\
        env.manifest=assets/data/figural/manifest.json
"""

from __future__ import annotations

import argparse
import sys

import torch
from isaaclab.app import AppLauncher

# Buffers that ``_pre_physics_step`` must NOT mutate when given a noop row.
# Drawn from all four figural envs — only those present on the current env count.
_NOOP_BUFFERS: tuple[str, ...] = (
    "_current_quat", "_target_quat",                                        # mental rotation
    "_agent_az_idx", "_agent_el_idx", "_target_az_idx", "_target_el_idx",   # perspective taking
    "_current_view", "_submitted_label_idx",                                # active closure
    "_target_positions", "_target_placed",                                  # spatial relation
    "_done_requested",                                                      # shared
)


# -- CLI (must come before any omni.* imports) --
parser = argparse.ArgumentParser(description="SpatialGym one-task smoke test.")
parser.add_argument("--task", required=True, help="Gym ID, e.g. SpatialGym-MentalRotation-v0.")
parser.add_argument("--num_steps", type=int, default=5, help="Random-agent steps before final reset.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

simulation_app = AppLauncher(args_cli).app

# -- Post-launch imports --
import gymnasium as gym  # noqa: E402

import spatial_gym.environmental  # noqa: F401, E402
import spatial_gym.figural        # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from spatial_gym.core.agents import RandomProxyAgent  # noqa: E402


def _snapshot(env) -> dict[str, torch.Tensor]:
    """Clone every NOOP-invariant tensor buffer that exists on ``env``."""
    return {
        name: getattr(env, name).clone()
        for name in _NOOP_BUFFERS
        if isinstance(getattr(env, name, None), torch.Tensor)
    }


@hydra_task_config(args_cli.task, "random_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env = gym.make(args_cli.task, cfg=env_cfg)
    base, vlm_env = env.unwrapped, env.unwrapped.create_vlm_env()
    agent = RandomProxyAgent(agent_cfg, vlm_env)
    print(f"[smoke] task={args_cli.task} num_envs={base.num_envs}")

    # 1. Reset → NOOP guard.
    vlm_env.reset()
    before = _snapshot(base)
    base.step(torch.zeros(base.num_envs, env_cfg.action_space, device=base.device))
    for name, prev in before.items():
        assert torch.equal(prev, getattr(base, name)), f"NOOP mutated buffer {name!r}"
    print(f"[smoke] NOOP leaves {len(before)} buffer(s) unchanged ✓")

    # 2. Reset → random rollout. RandomProxyAgent ignores conversations.
    vlm_env.reset()
    for step in range(args_cli.num_steps):
        actions = agent.act([[] for _ in range(base.num_envs)])
        _, _, terminated, _, info = vlm_env.step(actions)
        if bool(info.get("success", torch.zeros_like(terminated)).any().item()):
            print(f"[smoke] step={step}: random agent solved a task — verify it isn't trivially solvable.")

    # 3. Final reset.
    vlm_env.reset()
    print("[smoke] reset → NOOP → rollout → reset all clean ✓")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
