"""MentalRotation task — Env and VLM Env (multi-turn sequential rotation)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import isaaclab.sim as sim_utils
import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.rotation import quat_normalize
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from .constants import ACT_IDX, ACTION_RE, CAMERA_EYE, OBJECT_CENTER, RotationState
from .mental_rotation_env_cfg import MentalRotationEnvCfg, MentalRotationVLMEnvCfg
from .mental_rotation_metrics import MentalRotationMetrics
from .rotation_utils import (
    DIFFICULTY_RANGES,
    build_reachable_map,
    random_grid_quaternion,
    shortest_rotation_sequence,
)


class MentalRotationEnv(BaseSpatialEnv):
    """Multi-turn Mental Rotation environment.

    Agent sees goal + current orientation images, issues rotation commands to align.
    Single kinematic object, render-twice at reset (goal then initial pose).
    """

    cfg: MentalRotationEnvCfg

    def __init__(self, cfg: MentalRotationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # Asset setup — build per-env flat list (repeats share the same entry)
        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
                filter_fn=lambda e: e.meta.get("difficulty") == cfg.difficulty,
            )
            cfg.scene.target_object.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            )

        super().__init__(cfg, render_mode, **kwargs)

        # Point each camera at the object center
        eye = self.scene.env_origins + torch.tensor(CAMERA_EYE, device=self.device)
        target = self.scene.env_origins + torch.tensor(OBJECT_CENTER, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

        # State buffers
        n = self.num_envs
        self._current_quat = torch.zeros(n, 4, device=self.device)
        self._current_quat[:, 0] = 1.0  # identity wxyz
        self._target_quat = self._current_quat.clone()
        self._goal_images = torch.zeros(n, cfg.camera_height, cfg.camera_width, 3, device=self.device, dtype=torch.uint8)
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)

        # Fallback axis for non-rotation rows — quat_from_angle_axis normalizes
        # its axis arg, so a zero vector would NaN. Shape (1, 3) for broadcast.
        self._safe_axis = torch.tensor([[0.0, 0.0, 1.0]], device=self.device)

        # Per-env pose RNGs — repeats of the same variation share the same seed
        self._pose_gens = [
            torch.Generator(device=self.device).manual_seed(
                derive_seed(cfg.seed, "pose", self._variation_ids[i].item())
            )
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
        """Apply rotation: actions is (N, 2) — [action_index, signed_multiplier].

        Non-rotation rows (NOOP, done) carry multiplier 0 by construction so the
        delta reduces to identity regardless of axis choice.
        """
        self.actions = actions.clone()

        dir_idx = actions[:, 0].long()
        multiplier = actions[:, 1]  # signed — carries direction

        # Accumulate: once an env requests `done`, the flag stays set until reset.
        self._done_requested = self._done_requested | (dir_idx == ACT_IDX["done"])

        # One canonical axis per rotation action (columns: X, Y, Z).
        axis = torch.zeros(self.num_envs, 3, device=self.device)
        axis[:, 0] = (dir_idx == ACT_IDX["roll"]).float()       # X line-of-sight
        axis[:, 1] = (dir_idx == ACT_IDX["tilt"]).float()       # Y horizontal
        axis[:, 2] = (dir_idx == ACT_IDX["turntable"]).float()  # Z vertical
        # Non-rotation rows have zero axis; swap in a unit vector so
        # quat_from_angle_axis's normalize doesn't NaN. Angle is already 0
        # for these rows, so the resulting quat is identity regardless.
        axis = torch.where(axis.any(dim=-1, keepdim=True), axis, self._safe_axis)

        angle = multiplier * math.radians(self.cfg.rotation_step_deg)
        delta_quat = quat_from_angle_axis(angle, axis)
        # World-frame rotation: delta applied in world frame
        self._current_quat = quat_normalize(quat_mul(delta_quat, self._current_quat))

        self._write_poses(self._current_quat)
        self._render_warmup()

    def _apply_action(self) -> None:
        pass  # kinematics only — poses written in _pre_physics_step

    def _get_observations(self) -> dict:
        """Always return goal + current images: ``(N, 2, H, W, 3)``."""
        obs = super()._get_observations()  # (N, 1, H, W, 3)
        goal = self._goal_images.unsqueeze(1)  # (N, 1, H, W, 3)
        obs["image"] = torch.cat([goal, obs["image"]], dim=1)  # (N, 2, H, W, 3)
        return obs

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
        self._sync_and_render()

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
        self._sync_and_render()

        self._done_requested[env_ids_t] = False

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

    # -- Dynamics-module state I/O (Phase 4) --

    def _resolve_env_ids(self, env_ids: Sequence[int] | None) -> torch.Tensor:
        """Coerce ``env_ids`` to a long tensor on ``self.device`` (defaults to all)."""
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[RotationState]:
        """Read per-env current quaternions as :class:`RotationState`."""
        ids = self._resolve_env_ids(env_ids).tolist()
        return [RotationState.from_tensor(self._current_quat[i]) for i in ids]

    def set_states(
        self, states: Sequence[RotationState], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write quaternions into ``self._current_quat`` (no sim flush)."""
        ids = self._resolve_env_ids(env_ids)
        quats = torch.tensor(
            [s.quat for s in states], device=self.device, dtype=self._current_quat.dtype,
        )
        self._current_quat[ids] = quats

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Flush ``self._current_quat`` for the given envs to sim."""
        self._write_poses(self._current_quat, env_ids=self._resolve_env_ids(env_ids))


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class MentalRotationVLMEnv(BaseVLMEnv):
    """VLM env for multi-turn Mental Rotation — parses rotation commands."""

    cfg: MentalRotationVLMEnvCfg

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Step 0: both [goal, current]; step N: [current] only."""
        all_images = super()._extract_images(obs)  # [[goal, current], ...]
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        """Format system prompt with task-specific values."""
        return self.cfg.system_prompt_template.format(
            step_deg=int(self.env.cfg.rotation_step_deg),
        )

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``turntable/tilt/roll [N]`` or ``done``; N is a signed int (default +1)."""
        match = ACTION_RE.search(text.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        arg = match.group(2)
        if name == "done":
            return {"action": "done", "extras": [0.0]}
        if name in ("turntable", "tilt", "roll"):
            multiplier = int(arg) if arg else 1
            return {"action": name, "extras": [float(multiplier)]}
        return {"action": None}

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
        """Sample a random rotation action (excludes done). E.g. ``"turntable 2"`` or ``"roll -1"``."""
        axis = self._rng.choice([a for a in self.cfg.action_set if a != "done"])
        multiplier = self._rng.choice([-3, -2, -1, 1, 2, 3])
        return f"{axis} {multiplier}"

