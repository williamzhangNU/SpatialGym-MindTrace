"""NovelPathDiscovery task — Env and VLM Env (skeleton)."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv

from .novel_path_discovery_env_cfg import NovelPathDiscoveryEnvCfg, NovelPathDiscoveryVLMEnvCfg


class NovelPathDiscoveryEnv(BaseSpatialEnv):
    """Novel Path Discovery environment (skeleton).

    Agent navigates a grid to find a goal via a novel path.
    """

    cfg: NovelPathDiscoveryEnvCfg

    def __init__(self, cfg: NovelPathDiscoveryEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)

    def create_vlm_env(self) -> NovelPathDiscoveryVLMEnv:
        """Factory: return the Novel Path Discovery VLM env."""
        return NovelPathDiscoveryVLMEnv(self, NovelPathDiscoveryVLMEnvCfg())

    def _setup_scene(self) -> None:
        # Scene assets declared in NovelPathDiscoverySceneCfg; only late-spawn here.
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
        # TODO: randomize start/goal positions, write poses to sim, call reset()


class NovelPathDiscoveryVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Novel Path Discovery — translates text actions to grid moves."""

    cfg: NovelPathDiscoveryVLMEnvCfg

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse navigation action; no extras (single-col tensor)."""
        text = text.strip().lower()
        return {"action": text if text in self.cfg.action_set else None}

    def format_observation(self, env_idx: int, obs: dict) -> str:
        """Format grid observation as text."""
        return "You see the grid environment. Choose your next move."

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        """Sample a random navigation action."""
        return rng.choice(self.cfg.action_set)
