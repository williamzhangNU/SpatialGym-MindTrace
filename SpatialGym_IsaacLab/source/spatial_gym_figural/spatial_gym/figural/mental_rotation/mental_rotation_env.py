"""MentalRotation task — Env and VLM Env."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path

import isaaclab.sim as sim_utils
import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import load_manifest
from spatial_gym.core.utils.seed import derive_seed

from .mental_rotation_env_cfg import MentalRotationEnvCfg, MentalRotationVLMEnvCfg


class MentalRotationEnv(BaseSpatialEnv):
    """Mental Rotation environment.

    Presents a reference 3D object and rotated candidates; agent picks the match.
    Single-step discrete task.
    """

    cfg: MentalRotationEnvCfg

    def __init__(self, cfg: MentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # -- Asset selection (before super().__init__) --
        assets_dir = Path(cfg.assets_dir) if cfg.assets_dir else None
        manifest = load_manifest(cfg.assets.manifest, assets_dir=assets_dir)
        all_objects = manifest["objects"]

        # Deterministic sample: pick K variations from the catalog
        rng = random.Random(derive_seed(cfg.seed, "asset"))
        k = cfg.num_variations
        self._selected_assets = rng.sample(all_objects, min(k, len(all_objects)))

        # Expand K assets -> K*B USD paths (one per env)
        usd_paths = []
        for entry in self._selected_assets:
            usd_paths.extend([entry.usd] * cfg.num_repeats)

        # Inject MultiUsdFileCfg into scene config
        cfg.scene.target_object.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths,
            random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        )

        # Camera resolution from shared config
        cfg.scene.camera.width = cfg.camera_width
        cfg.scene.camera.height = cfg.camera_height

        super().__init__(cfg, render_mode, **kwargs)

        self._correct_answers = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Pre-generate per-env pose RNGs — each reset advances the generator,
        # producing different (but deterministic) poses across episodes.
        self._pose_gens = [
            torch.Generator(device=self.device).manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(self.num_envs)
        ]

    def create_vlm_env(self) -> MentalRotationVLMEnv:
        """Factory: return the Mental Rotation VLM env."""
        return MentalRotationVLMEnv(self, MentalRotationVLMEnvCfg())

    def _setup_scene(self) -> None:
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        pass  # discrete task — no physics actuation

    def _get_observations(self) -> dict:
        """Extract camera RGB as observation."""
        image = self.scene["camera"].data.output["rgb"][..., :3]  # (N, H, W, 3)
        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs, "image": image}

    def _get_rewards(self) -> torch.Tensor:
        chosen = self.actions.squeeze(-1).long()
        return (chosen == self._correct_answers).float()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = range(self.num_envs)

        target = self.scene["target_object"]
        root_state = target.data.default_root_state.clone()

        lo, hi = self.cfg.rotation_range
        for idx in env_ids:
            # Random rotation around Z axis (yaw)
            angle_deg = torch.empty(1, device=self.device).uniform_(lo, hi, generator=self._pose_gens[idx]).item()
            angle_rad = math.radians(angle_deg)
            half = angle_rad / 2.0
            # Quaternion for Z rotation: (w, x, y, z) = (cos(a/2), 0, 0, sin(a/2))
            root_state[idx, 3] = math.cos(half)  # w
            root_state[idx, 4] = 0.0  # x
            root_state[idx, 5] = 0.0  # y
            root_state[idx, 6] = math.sin(half)  # z

            self._correct_answers[idx] = 0  # placeholder — correct answer logic TBD

        # Offset by env origins (world frame)
        root_state[:, :3] += self.scene.env_origins

        target.write_root_pose_to_sim(root_state[:, :7])
        target.write_root_velocity_to_sim(root_state[:, 7:])
        target.reset()


class MentalRotationVLMEnv(BaseVLMEnv):
    """VLM env for Mental Rotation — translates text actions to tensor indices."""

    cfg: MentalRotationVLMEnvCfg

    def parse_action(self, text: str) -> dict:
        """Parse letter choice (A/B/C/D) from VLM response."""
        text = text.strip().upper()
        action = text[0] if text and text[0] in self.cfg.action_set else self.cfg.action_set[0]
        return {"action": action}

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format observation as a text prompt."""
        return (
            "Observe the reference object and the rotated candidates. "
            "Which candidate (A, B, C, or D) matches the reference object?"
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random choice."""
        return random.choice(self.cfg.action_set)
