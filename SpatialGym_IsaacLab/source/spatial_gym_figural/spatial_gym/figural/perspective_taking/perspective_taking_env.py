"""Perspective Taking (T3) -- Env and VLM Env.

Agent orbits a camera around a CLEVR scene (loaded from manifest) and selects
which of 4 candidate images matches the viewpoint of a virtual avatar.
Camera uses a discrete orbital model: azimuth 0-330 x elevation 0-90, 30 deg
steps, giving 48 viewpoints.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.rotation import look_at_quat
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .constants import (
    AVATAR_MARKER_DISTANCE,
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
    NUM_CANDIDATES,
    SCENE_CENTER,
    SUBMIT_BASE_IDX,
    all_viewpoints,
    spherical_to_cartesian,
)
from .perspective_taking_env_cfg import (
    PerspectiveTakingEnvCfg,
    PerspectiveTakingVLMEnvCfg,
)


class PerspectiveTakingEnv(BaseSpatialEnv):
    """Perspective Taking environment (T3).

    Each episode: place avatar at a random viewpoint, render 4 candidate images
    (1 correct + 3 distractors), let agent orbit the camera to explore, then
    submit which candidate matches the avatar view.

    CLEVR scene objects are loaded from manifest via ``MultiUsdFileCfg`` (same
    pattern as MentalRotation). Each env gets a different scene; scenes persist
    across episodes within the same env.
    """

    cfg: PerspectiveTakingEnvCfg

    def __init__(self, cfg: PerspectiveTakingEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # Asset setup -- load CLEVR scene USDs from manifest (before super().__init__)
        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            )
            cfg.scene.target_scene.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            )

        super().__init__(cfg, render_mode, **kwargs)

        n = self.num_envs
        h, w = cfg.camera_height, cfg.camera_width

        # Per-env camera state (azimuth, elevation in degrees)
        self._agent_az = [60.0] * n
        self._agent_el = [30.0] * n

        # Per-env avatar viewpoint
        self._avatar_az = [0.0] * n
        self._avatar_el = [0.0] * n

        # Candidate images and correct answer
        self._candidate_images = torch.zeros(
            n, NUM_CANDIDATES, h, w, 3, device=self.device, dtype=torch.uint8,
        )
        self._correct_idx = [0] * n
        self._submitted_idx: list[int | None] = [None] * n

        # Per-env RNGs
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
            elif SUBMIT_BASE_IDX <= idx < SUBMIT_BASE_IDX + NUM_CANDIDATES:
                self._submitted_idx[i] = idx - SUBMIT_BASE_IDX

        self._update_camera_poses()
        self._render_warmup()

    def _get_observations(self) -> dict:
        """Step 0: (N, 1+NUM_CANDIDATES, H, W, 3); later steps: (N, 1, H, W, 3)."""
        obs = super()._get_observations()  # (N, 1, H, W, 3)
        first_step = self.episode_length_buf == 0
        if first_step.any():
            full = torch.cat([self._candidate_images, obs["image"]], dim=1)  # (N, 5, H, W, 3)
            padded = torch.zeros_like(full)
            padded[first_step] = full[first_step]
            padded[~first_step, -1:] = obs["image"][~first_step]
            obs["image"] = padded
        return obs

    def _get_rewards(self) -> torch.Tensor:
        rewards = torch.zeros(self.num_envs, device=self.device)
        for i in range(self.num_envs):
            if self._submitted_idx[i] is not None:
                rewards[i] = 1.0 if self._submitted_idx[i] == self._correct_idx[i] else -1.0
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        submitted = torch.tensor(
            [s is not None for s in self._submitted_idx],
            device=self.device, dtype=torch.bool,
        )
        truncated = self.episode_length_buf >= self.max_episode_length

        self._step_info["success"] = torch.tensor(
            [
                (self._submitted_idx[i] == self._correct_idx[i])
                if self._submitted_idx[i] is not None else False
                for i in range(self.num_envs)
            ],
            device=self.device, dtype=torch.bool,
        )
        return submitted, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        # Hide marker before candidate generation (needs sim.step to sync Fabric)
        self._hide_marker_all()

        for idx in env_ids:
            rng = self._rngs[idx]

            # 1. Pick avatar viewpoint
            min_diff, max_diff = DIFFICULTY_RANGES.get(self.cfg.difficulty, (30, 60))
            self._avatar_az[idx] = float(rng.choice(range(0, 360, int(AZIMUTH_STEP_DEG))))
            el_choices = range(int(MIN_ELEVATION_DEG), int(MAX_ELEVATION_DEG) + 1, int(ELEVATION_STEP_DEG))
            self._avatar_el[idx] = float(rng.choice(el_choices))

            # 2. Generate candidate images (before placing marker so it's not visible)
            self._generate_candidates(idx, rng)

            # 3. Place avatar marker (visible during agent exploration)
            self._move_avatar_marker(idx)

            # 4. Pick agent initial viewpoint (at least min_diff degrees away)
            az_steps = rng.randint(
                min_diff // int(AZIMUTH_STEP_DEG),
                max_diff // int(AZIMUTH_STEP_DEG),
            )
            az_offset = az_steps * int(AZIMUTH_STEP_DEG)
            if rng.random() < 0.5:
                az_offset = -az_offset
            self._agent_az[idx] = (self._avatar_az[idx] + az_offset) % 360
            self._agent_el[idx] = float(rng.choice(el_choices))

            self._submitted_idx[idx] = None

        # Set camera to agent starting positions
        self._update_camera_poses()
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

    # -- Avatar marker --

    def _move_avatar_marker(self, env_idx: int) -> None:
        """Move the avatar cone to the avatar's viewpoint position."""
        marker = self.scene["avatar_marker"]
        pos = spherical_to_cartesian(
            self._avatar_az[env_idx], self._avatar_el[env_idx],
            AVATAR_MARKER_DISTANCE, tuple(SCENE_CENTER),
        )
        world_pos = self.scene.env_origins[env_idx].clone()
        world_pos[0] += pos[0]
        world_pos[1] += pos[1]
        world_pos[2] += pos[2]

        quat = look_at_quat(pos, SCENE_CENTER)
        pose = torch.zeros(1, 7, device=self.device)
        pose[0, :3] = world_pos
        pose[0, 3:7] = torch.tensor(quat, device=self.device, dtype=torch.float32)
        vel = torch.zeros(1, 6, device=self.device)
        ids = torch.tensor([env_idx], device=self.device, dtype=torch.long)
        marker.write_root_pose_to_sim(pose, env_ids=ids)
        marker.write_root_velocity_to_sim(vel, env_ids=ids)
        marker.reset(env_ids=ids)

    # -- Candidate image generation --

    def _hide_marker_all(self) -> None:
        """Move all avatar markers underground and flush to Fabric."""
        marker = self.scene["avatar_marker"]
        pose = marker.data.root_state_w[:, :7].clone()
        pose[:, 2] = -200.0
        pose[:, 3] = 1.0
        pose[:, 4:7] = 0.0
        vel = torch.zeros(self.num_envs, 6, device=self.device)
        marker.write_root_pose_to_sim(pose)
        marker.write_root_velocity_to_sim(vel)
        marker.reset()
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)

    def _generate_candidates(self, env_idx: int, rng: random.Random) -> None:
        """Render 4 candidate images from distinct viewpoints; one is the avatar's."""
        viewpoints = all_viewpoints()
        avatar_vp = (self._avatar_az[env_idx], self._avatar_el[env_idx])

        others = [vp for vp in viewpoints if vp != avatar_vp]
        distractors = rng.sample(others, NUM_CANDIDATES - 1)

        candidates = distractors + [avatar_vp]
        rng.shuffle(candidates)
        self._correct_idx[env_idx] = candidates.index(avatar_vp)

        idx_t = torch.tensor([env_idx], device=self.device, dtype=torch.long)
        for c_i, (az, el) in enumerate(candidates):
            cam_pos = spherical_to_cartesian(az, el, CAMERA_DISTANCE, tuple(SCENE_CENTER))
            eye = self.scene.env_origins[env_idx:env_idx + 1].clone()
            eye[0, 0] += cam_pos[0]
            eye[0, 1] += cam_pos[1]
            eye[0, 2] += cam_pos[2]
            target = self.scene.env_origins[env_idx:env_idx + 1].clone()
            target[0, 0] += SCENE_CENTER[0]
            target[0, 1] += SCENE_CENTER[1]
            target[0, 2] += SCENE_CENTER[2]

            self.scene["camera"].set_world_poses_from_view(eye, target, env_ids=idx_t)
            self.scene.write_data_to_sim()
            self.sim.step(render=True)
            self.scene.update(self.physics_dt)
            self._render_warmup()

            rgb = self.scene["camera"].data.output["rgb"][env_idx, ..., :3]
            if rgb.is_floating_point():
                rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8)
            self._candidate_images[env_idx, c_i] = rgb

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
            eyes.append([
                origin[0].item() + cam_pos[0],
                origin[1].item() + cam_pos[1],
                origin[2].item() + cam_pos[2],
            ])
            targets.append([
                origin[0].item() + SCENE_CENTER[0],
                origin[1].item() + SCENE_CENTER[1],
                origin[2].item() + SCENE_CENTER[2],
            ])
        eye_t = torch.tensor(eyes, device=self.device, dtype=torch.float32)
        target_t = torch.tensor(targets, device=self.device, dtype=torch.float32)
        self.scene["camera"].set_world_poses_from_view(eye_t, target_t)

    # -- Info --

    def episode_info(self) -> dict:
        return {
            "avatar_az": list(self._avatar_az),
            "avatar_el": list(self._avatar_el),
            "correct_idx": list(self._correct_idx),
        }


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class PerspectiveTakingVLMEnv(BaseVLMEnv):
    """VLM env for Perspective Taking -- parses orbit/submit actions."""

    cfg: PerspectiveTakingVLMEnvCfg

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Step 0: [cand1..4, current]; later: [current] only."""
        all_images = super()._extract_images(obs)
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def parse_action(self, text: str) -> dict:
        t = text.strip().lower()
        for i in range(1, NUM_CANDIDATES + 1):
            if f"submit_{i}" in t or f"submit {i}" in t:
                return {"action": f"submit_{i}"}
        if "+az" in t:
            return {"action": "+az"}
        if "-az" in t:
            return {"action": "-az"}
        if "+el" in t:
            return {"action": "+el"}
        if "-el" in t:
            return {"action": "-el"}
        return {"action": "noop"}

    def format_observation(self, env_idx: int, info: dict) -> str:
        step = self.env.episode_length_buf[env_idx].item()
        env: PerspectiveTakingEnv = self.env  # type: ignore[assignment]
        az = env._agent_az[env_idx]
        el = env._agent_el[env_idx]
        if step == 0:
            parts = []
            for i in range(NUM_CANDIDATES):
                parts.append(f"Candidate {i + 1}: {IMAGE_PLACEHOLDER}")
            parts.append(f"Your current view (az={az:.0f}, el={el:.0f}): {IMAGE_PLACEHOLDER}")
            return "\n".join(parts)
        return f"Current view (az={az:.0f}, el={el:.0f}): {IMAGE_PLACEHOLDER}"

    def sample_random_action(self, env_idx: int) -> str:
        return random.choice(["+az", "-az", "+el", "-el",
                              "submit_1", "submit_2", "submit_3", "submit_4"])
