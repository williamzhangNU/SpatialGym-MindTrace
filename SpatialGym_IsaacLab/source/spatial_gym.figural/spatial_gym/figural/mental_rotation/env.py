"""MentalRotation task — Env and VLM Env Wrapper."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnvWrapper

from .cfg import MentalRotationEnvCfg, MentalRotationVLMEnvWrapperCfg


class MentalRotationEnv(BaseSpatialEnv):
    """Mental Rotation environment.

    Presents a reference 3D object and rotated candidates; agent picks the match.

    To implement:
        _setup_scene(): spawn reference + candidate rigid objects via InteractiveSceneCfg.
        _reset_idx(): randomize rotations per variation using self.variation_ids.
        _get_observations(): return camera-rendered images as tensor obs.
        _get_rewards(): compare chosen action with correct answer.
        _get_dones(): single-step task, always terminate after one action.
    """

    cfg: MentalRotationEnvCfg

    def __init__(self, cfg: MentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)
        self._correct_answers = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def create_wrapper(self) -> MentalRotationVLMEnvWrapper:
        """Factory: return the Mental Rotation VLM env wrapper."""
        return MentalRotationVLMEnvWrapper(self, MentalRotationVLMEnvWrapperCfg())

    def _setup_scene(self) -> None:
        # Ground plane (absolute path — shared across envs)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        # Lighting (absolute path — shared)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        # TODO: declare rigid objects in InteractiveSceneCfg using {ENV_REGEX_NS}/... paths
        # TODO: add TiledCamera to scene for VLM observation rendering
        # Clone and filter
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
        # Reward = 1.0 if chosen action matches correct answer
        chosen = self.actions.squeeze(-1).long()
        correct = (chosen == self._correct_answers).float()
        return correct

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Single-step task: always terminates after one action
        terminated = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = range(self.num_envs)
        # TODO: randomize object rotations per variation using self.variation_ids
        # TODO: write_root_pose_to_sim + write_root_velocity_to_sim, then reset()
        for idx in env_ids:
            self._correct_answers[idx] = random.randint(0, self.cfg.num_choices - 1)


class MentalRotationVLMEnvWrapper(BaseVLMEnvWrapper):
    """VLM env wrapper for the Mental Rotation task.

    To implement:
        parse_action(): extract letter choice (A/B/C/D) from VLM response text.
        format_observation(): describe the scene for VLM prompt.
        sample_random_action(): return random choice for debug.
    """

    cfg: MentalRotationVLMEnvWrapperCfg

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
