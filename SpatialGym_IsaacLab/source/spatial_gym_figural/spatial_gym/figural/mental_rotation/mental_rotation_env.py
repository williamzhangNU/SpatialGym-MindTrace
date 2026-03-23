"""MentalRotation task — Env and VLM Env (multi-turn sequential rotation)."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from spatial_gym.core.assets import load_manifest
from spatial_gym.core.utils.rotation import quat_normalize
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from .rotation_utils import (
    DIFFICULTY_RANGES,
    build_reachable_map,
    random_grid_quaternion,
    shortest_rotation_sequence,
)
from spatial_gym.core.utils.seed import derive_seed
from .mental_rotation_env_cfg import (
    MentalRotationEnvCfg, MentalRotationVLMEnvCfg, _CAMERA_EYE, _OBJECT_CENTER,
)
from .mental_rotation_metrics import MentalRotationMetrics

# Batch-friendly lookup tables mapping action index → rotation axis and direction.
# Indices match action_set: ["noop", "+x", "-x", "+y", "-y", "+z", "-z", "done"]
# For index i: axis = _AXES[i], angle = _SIGNS[i] * multiplier * step_deg.
# Noop uses zero axis + zero sign → identity quaternion.
_AXES = torch.tensor([
    [1, 0, 0],  # 0: noop — unit vector required by quat_from_angle_axis; sign=0 → identity
    [1, 0, 0], [1, 0, 0],  # 1: +x, 2: -x
    [0, 1, 0], [0, 1, 0],  # 3: +y, 4: -y
    [0, 0, 1], [0, 0, 1],  # 5: +z, 6: -z
    [1, 0, 0],  # 7: done — no rotation (sign=0 → identity)
], dtype=torch.float32)

_SIGNS = torch.tensor([0, 1, -1, 1, -1, 1, -1, 0], dtype=torch.float32)

_DONE_IDX = 7


class MentalRotationEnv(BaseSpatialEnv):
    """Multi-turn Mental Rotation environment.

    Agent sees goal + current orientation images, issues rotation commands to align.
    Single kinematic object, render-twice at reset (goal then initial pose).
    """

    cfg: MentalRotationEnvCfg

    def __init__(self, cfg: MentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # -- Asset setup (before super().__init__) --
        if cfg.manifest:
            manifest = load_manifest(cfg.manifest)
            all_objects = manifest["objects"]

            rng = random.Random(derive_seed(cfg.seed, "asset"))
            k = cfg.num_variations
            selected = rng.sample(all_objects, min(k, len(all_objects)))

            usd_paths = []
            for entry in selected:
                usd_paths.extend([entry.usd] * cfg.num_repeats)

            cfg.scene.target_object.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            )

        # Sync camera resolution before scene construction
        cfg.scene.camera.width = cfg.camera_width
        cfg.scene.camera.height = cfg.camera_height

        super().__init__(cfg, render_mode, **kwargs)

        # Point each camera at the object center
        eye = self.scene.env_origins + torch.tensor(_CAMERA_EYE, device=self.device)
        target = self.scene.env_origins + torch.tensor(_OBJECT_CENTER, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

        # State buffers
        n = self.num_envs
        self._current_quat = torch.zeros(n, 4, device=self.device)
        self._current_quat[:, 0] = 1.0  # identity wxyz
        self._target_quat = self._current_quat.clone()
        self._goal_images = torch.zeros(n, cfg.camera_height, cfg.camera_width, 3, device=self.device, dtype=torch.uint8)
        self._is_reset = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)

        # Axis/sign lookup on device
        self._axes = _AXES.to(self.device)
        self._signs = _SIGNS.to(self.device)

        # Per-env pose RNGs for reproducibility
        self._pose_gens = [
            torch.Generator(device=self.device).manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        """Per-env privileged info: shortest path from current to goal."""
        shortest_steps = []
        for i in range(self.num_envs):
            seq = shortest_rotation_sequence(
                self._current_quat[i], self._target_quat[i],
                self.cfg.rotation_step_deg, max_depth=self.cfg.max_episode_steps,
            )
            shortest_steps.append(len(seq))
        return {"shortest_steps": shortest_steps}

    def create_metrics(self) -> MentalRotationMetrics:
        """Factory: return Mental Rotation metrics calculator."""
        return MentalRotationMetrics()

    def create_vlm_env(self) -> MentalRotationVLMEnv:
        """Factory: return the Mental Rotation VLM env."""
        return MentalRotationVLMEnv(self, MentalRotationVLMEnvCfg())

    # -- Scene setup --

    def _setup_scene(self) -> None:
        """Ensure target object prims have RigidBodyAPI before sim.reset()."""
        super()._setup_scene()
        ensure_rigid_body_api(
            self.cfg.scene.target_object.prim_path,
            self.cfg.scene.target_object.spawn.rigid_props,
        )

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Apply rotation: actions is (N, 2) — [direction_index, multiplier]."""
        self.actions = actions.clone()

        dir_idx = actions[:, 0].long()
        multiplier = actions[:, 1]

        self._done_requested = dir_idx == _DONE_IDX

        axis = self._axes[dir_idx]        # (N, 3)
        sign = self._signs[dir_idx]       # (N,)
        angle = sign * multiplier * math.radians(self.cfg.rotation_step_deg)

        delta_quat = quat_from_angle_axis(angle, axis)
        # World-frame rotation: delta applied in world frame
        self._current_quat = quat_normalize(quat_mul(delta_quat, self._current_quat))

        self._write_poses(self._current_quat)

    def _apply_action(self) -> None:
        pass  # kinematics only — poses written in _pre_physics_step

    def _get_observations(self) -> dict:
        """Return variable-length image list: 2 images on reset turn, 1 otherwise."""
        camera_rgb = self.scene["camera"].data.output["rgb"][..., :3]  # (N, H, W, 3)

        images: list[list[torch.Tensor]] = []
        for i in range(self.num_envs):
            if self._is_reset[i]:
                images.append([self._goal_images[i], camera_rgb[i]])
                self._is_reset[i] = False
            else:
                images.append([camera_rgb[i]])

        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs, "image": images}

    def _get_rewards(self) -> torch.Tensor:
        """Placeholder reward (0)."""
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminated only when agent issues 'done'; truncated by episode length."""
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        # Success = agent said "done" AND pose is aligned with goal
        threshold = math.radians(self.cfg.rotation_step_deg) * 0.1
        quat_err = quat_error_magnitude(self._current_quat, self._target_quat)
        self._step_info["success"] = terminated & (quat_err < threshold)

        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal image, then set grid-aligned initial pose."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        step_deg = self.cfg.rotation_step_deg
        min_s, max_s = DIFFICULTY_RANGES[self.cfg.difficulty]

        # 1. Set goal quats (random grid-aligned or identity), render, capture
        if self.cfg.random_goal:
            for idx in env_ids:
                self._target_quat[idx] = random_grid_quaternion(
                    step_deg, self.device, self._pose_gens[idx],
                )
        else:
            self._target_quat[env_ids_t] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        self._write_poses(self._target_quat, env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # 2. Pick initial pose from reachable map at the requested difficulty
        for idx in env_ids:
            reachable = build_reachable_map(self._target_quat[idx], step_deg, max_s)
            candidates = []
            for d in range(min_s, max_s + 1):
                candidates.extend(reachable.get(d, []))
            assert candidates, f"No reachable poses found for difficulty {self.cfg.difficulty}"
            pick = torch.randint(
                0, len(candidates), (1,),
                device=self.device, generator=self._pose_gens[idx],
            ).item()
            self._current_quat[idx] = candidates[pick][0]

        self._write_poses(self._current_quat, env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)

        # 3. Clear done flag and mark as reset (so _get_observations returns 2 images)
        self._done_requested[env_ids_t] = False
        self._is_reset[env_ids_t] = True

    # -- Helpers --

    def _write_poses(
        self, quats: torch.Tensor, env_ids: torch.Tensor | None = None,
    ) -> None:
        """Write quaternion poses to sim for given env_ids (or all envs)."""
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

class MentalRotationVLMEnv(BaseVLMEnv):
    """VLM env for multi-turn Mental Rotation — parses rotation commands."""

    cfg: MentalRotationVLMEnvCfg

    _ACTION_RE = re.compile(r'([+-][xyz])\s*(\d+)?', re.IGNORECASE)

    def get_system_prompt(self) -> str:
        """Format system prompt with task-specific values."""
        return self.cfg.system_prompt_template.format(
            step_deg=int(self.env.cfg.rotation_step_deg),
        )

    def parse_action(self, text: str) -> dict:
        """Parse ``{direction} [N]`` or ``noop`` from VLM response.

        Example: ``"+x 3"`` → ``{"action": "+x", "multiplier": 3}``,
        ``"noop"`` → ``{"action": "noop", "multiplier": 1}``.

        Args:
            text: Raw VLM output.

        Returns:
            Dict with ``"action"`` (str) and ``"multiplier"`` (int).
        """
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
        """Format text prompt with ``<IMAGE>`` placeholders for image positions.

        Step 0 (2 images): goal + current with placeholders.
        Step N (1 image): current orientation only.
        """
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"GOAL orientation: {IMAGE_PLACEHOLDER} "
                f"Your CURRENT orientation: {IMAGE_PLACEHOLDER} "
                "Rotate to match the goal."
            )
        return f"Step {step}: current orientation is {IMAGE_PLACEHOLDER}"

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random rotation action (excludes noop).

        Example: ``"+y 1"`` or ``"-z 2"``.
        """
        direction = random.choice(["+x", "-x", "+y", "-y", "+z", "-z"])
        multiplier = random.randint(1, 3)
        return direction if multiplier == 1 else f"{direction} {multiplier}"

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions to ``((N, 2) tensor, parsed_actions)``.

        Example: ``["+x 2", "noop"]`` → ``(tensor([[1, 2], [0, 1]]), ["+x", "noop"])``.
        """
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
