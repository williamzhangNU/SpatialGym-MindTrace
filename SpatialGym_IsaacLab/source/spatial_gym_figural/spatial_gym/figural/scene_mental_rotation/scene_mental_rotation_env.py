"""SceneMentalRotation task — Env and VLM Env (multi-turn scene rotation).

Like MentalRotation but the target is a multi-object CLEVR-style scene loaded
from a pre-generated USD. The entire scene rotates as a single rigid body.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.rotation import quat_normalize
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from spatial_gym.figural.mental_rotation.rotation_utils import (
    DIFFICULTY_RANGES,
    build_reachable_map,
    random_grid_quaternion,
    shortest_rotation_sequence,
)

from .constants import AXES, CAMERA_EYE, DONE_IDX, OBJECT_CENTER, SIGNS
from .scene_mental_rotation_env_cfg import (
    SceneMentalRotationEnvCfg,
    SceneMentalRotationVLMEnvCfg,
)


class SceneMentalRotationEnv(BaseSpatialEnv):
    """Multi-turn scene-level mental rotation environment.

    Agent sees goal + current orientation images of a CLEVR-style scene,
    issues rotation commands to align the entire scene with the goal.
    """

    cfg: SceneMentalRotationEnvCfg

    def __init__(self, cfg: SceneMentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # Asset setup — load scene USDs from manifest
        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            )
            cfg.scene.target_object.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            )

        super().__init__(cfg, render_mode, **kwargs)

        # Point cameras at scene center
        eye = self.scene.env_origins + torch.tensor(CAMERA_EYE, device=self.device)
        target = self.scene.env_origins + torch.tensor(OBJECT_CENTER, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

        # State buffers
        n = self.num_envs
        self._current_quat = torch.zeros(n, 4, device=self.device)
        self._current_quat[:, 0] = 1.0  # identity wxyz
        self._target_quat = self._current_quat.clone()
        self._goal_images = torch.zeros(
            n, cfg.camera_height, cfg.camera_width, 3,
            device=self.device, dtype=torch.uint8,
        )
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)

        # Axis/sign lookup on device
        self._axes = AXES.to(self.device)
        self._signs = SIGNS.to(self.device)

        # Per-env pose RNGs
        self._pose_gens = [
            torch.Generator(device=self.device).manual_seed(
                derive_seed(cfg.seed, "pose", self._variation_ids[i].item())
            )
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        shortest_steps = []
        for i in range(self.num_envs):
            seq = shortest_rotation_sequence(
                self._current_quat[i], self._target_quat[i],
                self.cfg.rotation_step_deg, max_depth=self.cfg.max_episode_steps,
            )
            shortest_steps.append(len(seq))
        return {"shortest_steps": shortest_steps}

    def create_metrics(self):
        """Reuse Mental Rotation metrics (same action/cost structure)."""
        from spatial_gym.figural.mental_rotation.mental_rotation_metrics import MentalRotationMetrics
        return MentalRotationMetrics()

    def create_vlm_env(self) -> SceneMentalRotationVLMEnv:
        return SceneMentalRotationVLMEnv(self, SceneMentalRotationVLMEnvCfg())

    # -- Scene setup --

    def _setup_scene(self) -> None:
        super()._setup_scene()
        ensure_rigid_body_api(
            self.cfg.scene.target_object.prim_path,
            self.cfg.scene.target_object.spawn.rigid_props,
        )

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

        dir_idx = actions[:, 0].long()
        multiplier = actions[:, 1]

        self._done_requested = dir_idx == DONE_IDX

        axis = self._axes[dir_idx]
        sign = self._signs[dir_idx]
        angle = sign * multiplier * math.radians(self.cfg.rotation_step_deg)

        delta_quat = quat_from_angle_axis(angle, axis)
        self._current_quat = quat_normalize(quat_mul(delta_quat, self._current_quat))

        self._write_poses(self._current_quat)
        self._render_warmup()

    def _apply_action(self) -> None:
        pass  # kinematics only

    def _get_observations(self) -> dict:
        obs = super()._get_observations()  # (N, 1, H, W, 3)
        goal = self._goal_images.unsqueeze(1)  # (N, 1, H, W, 3)
        obs["image"] = torch.cat([goal, obs["image"]], dim=1)  # (N, 2, H, W, 3)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        threshold = math.radians(self.cfg.rotation_step_deg) * 0.1
        quat_err = quat_error_magnitude(self._current_quat, self._target_quat)
        self._step_info["success"] = terminated & (quat_err < threshold)

        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        step_deg = self.cfg.rotation_step_deg
        min_s, max_s = DIFFICULTY_RANGES[self.cfg.difficulty]

        # 1. Set goal quats, render, capture
        if self.cfg.random_goal:
            for idx in env_ids:
                self._target_quat[idx] = random_grid_quaternion(
                    step_deg, self.device, self._pose_gens[idx],
                )
        else:
            self._target_quat[env_ids_t] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device,
            )

        self._write_poses(self._target_quat, env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # 2. Pick initial pose from reachable map
        for idx in env_ids:
            reachable = build_reachable_map(self._target_quat[idx], step_deg, max_s)
            candidates = []
            for d in range(min_s, max_s + 1):
                candidates.extend(reachable.get(d, []))
            assert candidates, f"No reachable poses for difficulty {self.cfg.difficulty}"
            pick = torch.randint(
                0, len(candidates), (1,),
                device=self.device, generator=self._pose_gens[idx],
            ).item()
            self._current_quat[idx] = candidates[pick][0]

        self._write_poses(self._current_quat, env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)

        self._done_requested[env_ids_t] = False

    # -- Helpers --

    def _write_poses(
        self, quats: torch.Tensor, env_ids: torch.Tensor | None = None,
    ) -> None:
        target = self.scene["target_object"]
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids

        n = len(ids)
        pose = torch.zeros(n, 7, device=self.device)
        pose[:, :3] = target.data.default_root_state[ids, :3] + self.scene.env_origins[ids]
        pose[:, 3:7] = quats[ids]

        vel = torch.zeros(n, 6, device=self.device)
        target.write_root_pose_to_sim(pose, env_ids=ids)
        target.write_root_velocity_to_sim(vel, env_ids=ids)
        target.reset(env_ids=ids)


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class SceneMentalRotationVLMEnv(BaseVLMEnv):
    """VLM env for scene-level mental rotation — same interface as MentalRotation."""

    cfg: SceneMentalRotationVLMEnvCfg

    _ACTION_RE = re.compile(r'([+-][xyz])\s*(\d+)?', re.IGNORECASE)

    def _extract_images(self, obs: dict) -> list[list]:
        all_images = super()._extract_images(obs)
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template.format(
            step_deg=int(self.env.cfg.rotation_step_deg),
        )

    def parse_action(self, text: str) -> dict:
        text = text.strip().lower()
        if "done" in text:
            return {"action": "done", "multiplier": 1}
        match = self._ACTION_RE.search(text)
        if match:
            direction = match.group(1)
            multiplier = int(match.group(2)) if match.group(2) else 1
            return {"action": direction, "multiplier": multiplier}
        return {"action": "noop", "multiplier": 1}

    def format_observation(self, env_idx: int, info: dict) -> str:
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"GOAL orientation: {IMAGE_PLACEHOLDER} "
                f"Your CURRENT orientation: {IMAGE_PLACEHOLDER} "
                "Rotate the scene to match the goal."
            )
        return f"Step {step}: current scene orientation is {IMAGE_PLACEHOLDER}"

    def sample_random_action(self, env_idx: int) -> str:
        direction = random.choice(["+x", "-x", "+y", "-y", "+z", "-z"])
        multiplier = random.randint(1, 3)
        return direction if multiplier == 1 else f"{direction} {multiplier}"

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        action_set = self.cfg.action_set
        rows: list[list[float]] = []
        parsed_actions: list[str] = []
        for t in text_actions:
            parsed = self.parse_action(t)
            action = parsed["action"]
            multiplier = parsed["multiplier"]
            idx = action_set.index(action) if action in action_set else 0
            rows.append([float(idx), float(multiplier)])
            parsed_actions.append(action_set[idx])
        tensor = torch.tensor(rows, device=self.env.device, dtype=torch.float32)
        return tensor, parsed_actions
