"""MentalRotation task — Env and VLM Env."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv

from .mental_rotation_env_cfg import MentalRotationEnvCfg, MentalRotationVLMEnvCfg


class MentalRotationEnv(BaseSpatialEnv):
    """Mental Rotation environment.

    Presents a reference 3D object and rotated candidates; agent picks the match.
    """

    cfg: MentalRotationEnvCfg

    def __init__(self, cfg: MentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)
        self._correct_answers = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def create_vlm_env(self) -> MentalRotationVLMEnv:
        """Factory: return the Mental Rotation VLM env."""
        return MentalRotationVLMEnv(self, MentalRotationVLMEnvCfg())

    def _setup_scene(self) -> None:
        # Scene assets declared in MentalRotationSceneCfg; only late-spawn here.
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        pass  # discrete task — no physics actuation

    def _get_observations(self) -> dict:
        # TODO: return camera observations via self.scene["camera"]
        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        chosen = self.actions.squeeze(-1).long()
        return (chosen == self._correct_answers).float()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Single-step: always terminates
        terminated = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = range(self.num_envs)
        # TODO: randomize rotations per variation, write poses to sim, call reset()
        for idx in env_ids:
            self._correct_answers[idx] = random.randint(0, self.cfg.num_choices - 1)


class MentalRotationVLMEnv(BaseVLMEnv):
    """VLM env for Mental Rotation — translates text actions to tensor indices."""

    cfg: MentalRotationVLMEnvCfg

    def parse_action(self, text: str) -> dict:
        """Parse letter choice (A/B/C/D) from VLM response."""
        text = text.strip().upper()
        action = text[0] if text and text[0] in self.cfg.action_set else self.cfg.action_set[0]
        return {"action": action}

    def format_observation(self, env_idx: int, obs: dict) -> str:
        """Format observation as a text prompt."""
        return (
            "Observe the reference object and the rotated candidates. "
            "Which candidate (A, B, C, or D) matches the reference object?"
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random choice."""
        return random.choice(self.cfg.action_set)
