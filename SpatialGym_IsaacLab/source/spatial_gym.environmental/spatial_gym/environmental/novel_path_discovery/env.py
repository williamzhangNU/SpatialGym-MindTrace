"""NovelPathDiscovery task — Env and VLM Env Wrapper (skeleton)."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnvWrapper

from .cfg import NovelPathDiscoveryEnvCfg, NovelPathDiscoveryVLMEnvWrapperCfg


class NovelPathDiscoveryEnv(BaseSpatialEnv):
    """Novel Path Discovery environment (skeleton).

    Agent navigates a grid to find a goal via a novel path.

    To implement:
        _setup_scene(): spawn grid walls + agent + goal via InteractiveSceneCfg.
        _reset_idx(): randomize start/goal positions per variation.
        _apply_action(): move agent rigid body based on discrete action.
        _get_observations(): return grid state + camera image.
        _get_rewards(): reward for reaching goal, penalty for revisiting.
        _get_dones(): terminate on goal reached, truncate on max steps.
    """

    cfg: NovelPathDiscoveryEnvCfg

    def __init__(self, cfg: NovelPathDiscoveryEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)

    def create_wrapper(self) -> NovelPathDiscoveryVLMEnvWrapper:
        """Factory: return the Novel Path Discovery VLM env wrapper."""
        return NovelPathDiscoveryVLMEnvWrapper(self, NovelPathDiscoveryVLMEnvWrapperCfg())

    def _setup_scene(self) -> None:
        # Ground plane (absolute path — shared)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # Lighting (absolute path — shared)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        # TODO: declare grid walls, agent, goal in InteractiveSceneCfg
        # TODO: add TiledCamera to scene for VLM observation rendering
        # Clone and filter
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        pass  # TODO: move agent rigid body in grid

    def _get_observations(self) -> dict:
        # TODO: return grid state + camera observations
        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # TODO: reward for reaching goal via novel path
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = self.episode_length_buf >= self.cfg.max_episode_steps
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        # TODO: randomize start/goal positions per variation
        # TODO: write_root_pose_to_sim + write_root_velocity_to_sim, then reset()


class NovelPathDiscoveryVLMEnvWrapper(BaseVLMEnvWrapper):
    """VLM env wrapper for the Novel Path Discovery task (skeleton).

    To implement:
        parse_action(): extract navigation command from VLM text.
        format_observation(): describe grid state + visible surroundings.
        sample_random_action(): return random direction for debug.
    """

    cfg: NovelPathDiscoveryVLMEnvWrapperCfg

    def parse_action(self, text: str) -> dict:
        """Parse navigation action from VLM response."""
        text = text.strip().lower()
        action = text if text in self.cfg.action_set else self.cfg.action_set[0]
        return {"action": action}

    def format_observation(self, env_idx: int, obs: dict) -> str:
        """Format grid observation as text."""
        return "You see the grid environment. Choose your next move."

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random navigation action."""
        return random.choice(self.cfg.action_set)
