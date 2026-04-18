"""Perspective Taking (T3) -- Env and VLM Env.

Agent orbits a camera around a CLEVR scene and finds the viewpoint that
matches a pre-rendered target image. No avatar marker or candidate images —
the task is purely image-matching via orbital camera control.

Camera model: azimuth 0-330° (12 steps × 30°) × elevation 30-90° (3 steps × 30°).
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .constants import (
    AZ_MINUS_IDX,
    AZ_PLUS_IDX,
    AZIMUTH_STEP_DEG,
    CAMERA_DISTANCE,
    DIFFICULTY_RANGES,
    EL_MINUS_IDX,
    EL_PLUS_IDX,
    ELEVATION_STEP_DEG,
    MAX_ELEVATION_DEG,
    MIN_ELEVATION_DEG,
    SCENE_CENTER,
    SUBMIT_IDX,
    spherical_to_cartesian,
)
from .perspective_taking_env_cfg import (
    PerspectiveTakingEnvCfg,
    PerspectiveTakingVLMEnvCfg,
)


class PerspectiveTakingEnv(BaseSpatialEnv):
    """Perspective Taking environment (T3).

    Each episode: pick a random target viewpoint, render a target image from
    that viewpoint, then let the agent orbit the camera to find and submit
    the matching viewpoint. Success = agent submits when az/el == target.
    """

    cfg: PerspectiveTakingEnvCfg

    def __init__(self, cfg: PerspectiveTakingEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            )
            cfg.scene.target_scene.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            )

        super().__init__(cfg, render_mode, **kwargs)

        n = self.num_envs
        h, w = cfg.camera_height, cfg.camera_width

        # Per-env agent camera state
        self._agent_az = [60.0] * n
        self._agent_el = [MIN_ELEVATION_DEG] * n

        # Per-env target viewpoint
        self._target_az = [0.0] * n
        self._target_el = [0.0] * n

        # Target image rendered at reset (H, W, 3) uint8 per env
        self._target_images = torch.zeros(n, h, w, 3, device=self.device, dtype=torch.uint8)

        # Whether the agent has submitted this episode
        self._submitted = [False] * n

        # Initial agent viewpoint captured at each reset (for episode_info)
        self._initial_agent_az = list(self._agent_az)
        self._initial_agent_el = list(self._agent_el)

        # Camera snapshots for trajectory logging
        self._prev_agent_az = list(self._agent_az)
        self._prev_agent_el = list(self._agent_el)

        self._rngs = [
            random.Random(derive_seed(cfg.seed, "pt", self._variation_ids[i].item()))
            for i in range(n)
        ]

    # -- Factories --

    def create_vlm_env(self) -> PerspectiveTakingVLMEnv:
        return PerspectiveTakingVLMEnv(self, PerspectiveTakingVLMEnvCfg())

    # -- Scene setup --

    def _setup_scene(self) -> None:
        super()._setup_scene()
        ensure_rigid_body_api(
            self.cfg.scene.target_scene.prim_path,
            self.cfg.scene.target_scene.spawn.rigid_props,
        )

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        self._prev_agent_az = list(self._agent_az)
        self._prev_agent_el = list(self._agent_el)

        for i in range(self.num_envs):
            idx = int(actions[i, 0].item())
            if idx == AZ_PLUS_IDX:
                self._agent_az[i] = (self._agent_az[i] + AZIMUTH_STEP_DEG) % 360
            elif idx == AZ_MINUS_IDX:
                self._agent_az[i] = (self._agent_az[i] - AZIMUTH_STEP_DEG) % 360
            elif idx == EL_PLUS_IDX:
                self._agent_el[i] = min(self._agent_el[i] + ELEVATION_STEP_DEG, MAX_ELEVATION_DEG)
            elif idx == EL_MINUS_IDX:
                self._agent_el[i] = max(self._agent_el[i] - ELEVATION_STEP_DEG, MIN_ELEVATION_DEG)
            elif idx == SUBMIT_IDX:
                self._submitted[i] = True
            else:
                raise ValueError(f"Invalid action index {idx} for env {i}; expected 0–{SUBMIT_IDX}.")

        self._update_camera_poses()
        self._render_warmup()

    def _get_observations(self) -> dict:
        """Always (N, 2, H, W, 3): [target_slot, current]. Target slot zeroed after step 0."""
        obs = super()._get_observations()  # (N, 1, H, W, 3)
        first_step = self.episode_length_buf == 0
        target_slot = self._target_images.unsqueeze(1).clone()  # (N, 1, H, W, 3)
        target_slot[~first_step] = 0
        obs["image"] = torch.cat([target_slot, obs["image"]], dim=1)  # (N, 2, H, W, 3)
        return obs

    @staticmethod
    def _az_match(az1: float, az2: float, tol: float = 1.0) -> bool:
        """Return True if two azimuths are within tol degrees (handles wrap-around)."""
        return abs(((az1 - az2 + 180) % 360) - 180) < tol

    def _viewpoint_match(self, i: int) -> bool:
        return (
            self._az_match(self._agent_az[i], self._target_az[i])
            and abs(self._agent_el[i] - self._target_el[i]) < 1.0
        )

    def _get_rewards(self) -> torch.Tensor:
        rewards = torch.zeros(self.num_envs, device=self.device)
        for i in range(self.num_envs):
            if self._submitted[i]:
                rewards[i] = 1.0 if self._viewpoint_match(i) else -1.0
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.tensor(self._submitted, device=self.device, dtype=torch.bool)
        truncated = self.episode_length_buf >= self.max_episode_length

        success = []
        for i in range(self.num_envs):
            if self._submitted[i]:
                success.append(self._viewpoint_match(i))
            else:
                success.append(False)
        self._step_info["success"] = torch.tensor(success, device=self.device, dtype=torch.bool)
        self._step_info["camera_az_before"] = torch.tensor(self._prev_agent_az, device=self.device)
        self._step_info["camera_el_before"] = torch.tensor(self._prev_agent_el, device=self.device)
        self._step_info["camera_az_after"] = torch.tensor(self._agent_az, device=self.device)
        self._step_info["camera_el_after"] = torch.tensor(self._agent_el, device=self.device)
        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        for idx in env_ids:
            rng = self._rngs[idx]
            min_az, max_az, min_el_steps, max_el_steps = DIFFICULTY_RANGES.get(
                self.cfg.difficulty, (30, 60, 0, 1),
            )

            # 1. Pick target viewpoint
            self._target_az[idx] = float(rng.choice(range(0, 360, int(AZIMUTH_STEP_DEG))))
            el_choices = range(int(MIN_ELEVATION_DEG), int(MAX_ELEVATION_DEG) + 1, int(ELEVATION_STEP_DEG))
            self._target_el[idx] = float(rng.choice(el_choices))

            # 2. Render target image
            self._render_target(idx)

            # 3. Pick agent start with az + el offsets
            az_steps = rng.randint(min_az // int(AZIMUTH_STEP_DEG), max_az // int(AZIMUTH_STEP_DEG))
            az_offset = az_steps * int(AZIMUTH_STEP_DEG)
            if rng.random() < 0.5:
                az_offset = -az_offset
            self._agent_az[idx] = (self._target_az[idx] + az_offset) % 360

            el_steps = rng.randint(min_el_steps, max_el_steps)
            el_offset = el_steps * int(ELEVATION_STEP_DEG)
            if rng.random() < 0.5:
                el_offset = -el_offset
            self._agent_el[idx] = float(
                max(MIN_ELEVATION_DEG, min(MAX_ELEVATION_DEG, self._target_el[idx] + el_offset))
            )
            self._initial_agent_az[idx] = self._agent_az[idx]
            self._initial_agent_el[idx] = self._agent_el[idx]

            self._submitted[idx] = False

        self._update_camera_poses()
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

    # -- Target image rendering --

    def _render_target(self, env_idx: int) -> None:
        """Render one frame from the target viewpoint and store in _target_images."""
        cam_pos = spherical_to_cartesian(
            self._target_az[env_idx], self._target_el[env_idx],
            CAMERA_DISTANCE, tuple(SCENE_CENTER),
        )
        idx_t = torch.tensor([env_idx], device=self.device, dtype=torch.long)
        eye = self.scene.env_origins[env_idx:env_idx + 1].clone()
        eye[0, 0] += cam_pos[0]
        eye[0, 1] += cam_pos[1]
        eye[0, 2] += cam_pos[2]
        target_pt = self.scene.env_origins[env_idx:env_idx + 1].clone()
        target_pt[0, 0] += SCENE_CENTER[0]
        target_pt[0, 1] += SCENE_CENTER[1]
        target_pt[0, 2] += SCENE_CENTER[2]

        self.scene["camera"].set_world_poses_from_view(eye, target_pt, env_ids=idx_t)
        self.sim.render()
        self.scene.update(self.physics_dt)
        self._render_warmup()

        rgb = self.scene["camera"].data.output["rgb"][env_idx, ..., :3]
        if rgb.is_floating_point():
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8)
        self._target_images[env_idx] = rgb

    # -- Camera control --

    def _update_camera_poses(self) -> None:
        """Set all cameras to their per-env (azimuth, elevation) positions."""
        eyes = []
        targets = []
        for i in range(self.num_envs):
            cam_pos = spherical_to_cartesian(
                self._agent_az[i], self._agent_el[i],
                CAMERA_DISTANCE, tuple(SCENE_CENTER),
            )
            origin = self.scene.env_origins[i]
            eyes.append([origin[0].item() + cam_pos[0],
                         origin[1].item() + cam_pos[1],
                         origin[2].item() + cam_pos[2]])
            targets.append([origin[0].item() + SCENE_CENTER[0],
                            origin[1].item() + SCENE_CENTER[1],
                            origin[2].item() + SCENE_CENTER[2]])
        self.scene["camera"].set_world_poses_from_view(
            torch.tensor(eyes, device=self.device, dtype=torch.float32),
            torch.tensor(targets, device=self.device, dtype=torch.float32),
        )

    # -- Info --

    def episode_info(self) -> dict:
        return {
            "target_az": list(self._target_az),
            "target_el": list(self._target_el),
            "initial_agent_az": list(self._initial_agent_az),
            "initial_agent_el": list(self._initial_agent_el),
        }


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class PerspectiveTakingVLMEnv(BaseVLMEnv):
    """VLM env for Perspective Taking -- parses orbit/submit actions."""

    cfg: PerspectiveTakingVLMEnvCfg

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Step 0: [target, current]; later: [current] only."""
        all_images = super()._extract_images(obs)
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def parse_action(self, text: str) -> dict:
        _ACTIONS = ("submit", "+az", "-az", "+el", "-el")
        tokens = {t.strip(".,;:!?\"'") for t in re.split(r"\s+", text.strip().lower())}
        for action in _ACTIONS:
            if action in tokens:
                return {"action": action}
        return {"action": "+az"}  # fallback: move rather than no-op

    def format_observation(self, env_idx: int, info: dict) -> str:
        env: PerspectiveTakingEnv = self.env  # type: ignore[assignment]
        az = env._agent_az[env_idx]
        el = env._agent_el[env_idx]
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"Target image: {IMAGE_PLACEHOLDER}\n"
                f"Your current view (az={az:.0f}, el={el:.0f}): {IMAGE_PLACEHOLDER}"
            )
        return f"Current view (az={az:.0f}, el={el:.0f}): {IMAGE_PLACEHOLDER}"

    def sample_random_action(self, env_idx: int) -> str:
        # 16 move entries vs 1 submit → ~6% submit probability; favours exploration
        moves = ["+az", "-az", "+el", "-el"]
        return random.choice(moves * 4 + ["submit"])
