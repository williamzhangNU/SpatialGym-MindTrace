"""MentalRotation task — Env and VLM Env (multi-turn sequential rotation)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np
import isaaclab.sim as sim_utils
import torch
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul

from spatial_gym.core import BaseSpatialEnv, BaseMultiTurnVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils import (
    make_per_env_torch_generators,
    set_camera_view_from_env,
    write_pose,
)
from spatial_gym.core.utils.answer_tag import extract_answer_tag
from spatial_gym.core.utils.rotation import quat_normalize
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from .constants import (
    ACT_IDX,
    ACTION_RE,
    ACTIONS,
    CAMERA_EYE,
    OBJECT_CENTER,
    ROTATION_AXES,
    RotationState,
)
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

        # Camera framing: scale focal length before the camera spawns — same
        # pre-spawn cfg-mutation pattern (and same single-use-cfg contract) as
        # the target_object spawn rewrite above.
        if cfg.camera_zoom != 1.0:
            cfg.scene.camera.spawn.focal_length *= cfg.camera_zoom

        super().__init__(cfg, render_mode, **kwargs)

        # Point each camera at the object center
        set_camera_view_from_env(
            self.scene["camera"], self.scene.env_origins,
            eye_local=CAMERA_EYE, target_local=OBJECT_CENTER,
        )

        n = self.num_envs
        # STATE: per-env current world-frame quaternion (wxyz).
        self._current_quat = torch.zeros(n, 4, device=self.device)
        self._current_quat[:, 0] = 1.0  # identity wxyz
        # Episode constant set in _reset_idx (used only for goal image + success check).
        self._target_quat = self._current_quat.clone()
        self._goal_images = torch.zeros(n, cfg.camera_height, cfg.camera_width, 3, device=self.device, dtype=torch.uint8)
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)

        # Fallback for zero-axis rows: ``quat_from_angle_axis`` would NaN on
        # a zero vector, but with angle 0 the resulting quat is identity.
        self._safe_axis = torch.tensor([[0.0, 0.0, 1.0]], device=self.device)

        # Per-action rotation axis indexed by ``dir_idx``; NOOP/done rows stay zero.
        self._action_axes = torch.zeros(len(ACTIONS) + 1, 3, device=self.device)
        for name, vec in ROTATION_AXES.items():
            self._action_axes[ACT_IDX[name]] = torch.tensor(vec, device=self.device)

        # Per-env pose RNGs — repeats of one variation share a seed.
        self._pose_gens = make_per_env_torch_generators(self, "pose")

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

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Compose a rotation delta into ``_current_quat``; latch the ``done`` flag.

        Actions are ``(N, 2) = [action_index, signed_multiplier]``. Non-rotation
        rows (NOOP, done) carry multiplier 0 so the delta is identity regardless
        of the axis lookup.
        """
        dir_idx = actions[:, 0].long()
        multiplier = actions[:, 1]

        # Once an env requests `done`, latch until reset.
        self._done_requested = self._done_requested | (dir_idx == ACT_IDX["done"])

        # Lookup per-action axis; replace zero rows (NOOP/done) with safe axis.
        axis = self._action_axes[dir_idx]
        axis = torch.where(axis.any(dim=-1, keepdim=True), axis, self._safe_axis)

        angle = multiplier * math.radians(self.cfg.rotation_step_deg)
        delta_quat = quat_from_angle_axis(angle, axis)
        self._current_quat = quat_normalize(quat_mul(delta_quat, self._current_quat))
        return None

    def _get_observations(self) -> dict:
        """Always return goal + current images: ``(N, 2, H, W, 3)``."""
        obs = super()._get_observations()
        goal = self._goal_images.unsqueeze(1)
        obs["image"] = torch.cat([goal, obs["image"]], dim=1)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Placeholder reward (0)."""
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminated only when agent issues 'done'; truncated by episode length."""
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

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

        # Sample target pose (privileged info; episode constant).
        if self.cfg.random_goal:
            for idx in env_ids:
                self._target_quat[idx] = random_grid_quaternion(
                    step_deg, self.device, self._pose_gens[idx],
                )
        else:
            self._target_quat[env_ids_t] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device,
            )

        # Sample initial pose from reachable map within the difficulty range.
        init_quat = torch.empty(len(env_ids), 4, device=self.device)
        for k, idx in enumerate(env_ids):
            reachable = build_reachable_map(self._target_quat[idx], step_deg, max_s)
            candidates = []
            for d in range(min_s, max_s + 1):
                candidates.extend(reachable.get(d, []))
            assert candidates, f"No reachable poses found for difficulty {self.cfg.difficulty}"
            pick = torch.randint(
                0, len(candidates), (1,),
                device=self.device, generator=self._pose_gens[idx],
            ).item()
            init_quat[k] = candidates[pick][0]

        self._done_requested[env_ids_t] = False

        # Pass 1: render goal (canonical state temporarily set to target).
        self._current_quat[env_ids_t] = self._target_quat[env_ids_t]
        self.commit_states(env_ids_t)
        self._sync_and_render()
        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # Pass 2: initial pose for the first observation.
        self._current_quat[env_ids_t] = init_quat
        self.commit_states(env_ids_t)
        self._sync_and_render()

    # -- Helpers --

    def _write_poses(
        self, quats: torch.Tensor, env_ids: torch.Tensor | None = None,
    ) -> None:
        """Write quaternion poses to sim for given env_ids (or all envs)."""
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        write_pose(
            self.scene["target_object"], self.scene.env_origins, ids,
            quat=quats[ids],
        )

    # -- Dynamics state I/O --

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[RotationState]:
        """Read per-env current quaternions as :class:`RotationState`."""
        return RotationState.from_tensors(
            {"quat": self._current_quat}, self._to_env_ids(env_ids),
        )

    def set_states(
        self, states: Sequence[RotationState], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write quaternions into ``self._current_quat`` (no sim flush)."""
        ids = self._to_env_ids(env_ids)
        self._current_quat[ids] = RotationState.to_tensors(states, self.device)["quat"]

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Flush ``self._current_quat`` for the given envs to sim."""
        self._write_poses(self._current_quat, env_ids=self._to_env_ids(env_ids))


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class MentalRotationVLMEnv(BaseMultiTurnVLMEnv):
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
        """Format system prompt with ``step_deg`` (answer-tag instruction added by base)."""
        return super().get_system_prompt().format(
            step_deg=int(self.env.cfg.rotation_step_deg),
        )

    @staticmethod
    def parse_action(text: str, env_idx: int) -> dict:
        """Parse ``yaw/pitch/roll [N]`` or ``done``; N is a signed int (default +1).

        Pure text→dict; ``@staticmethod`` so ``MentalRotationGraph.sample_action``
        can call it without holding an env instance.

        Prefers the content of ``<answer>...</answer>``; falls back to scanning
        the full reply so models that omit the tag still work.
        """
        scope = extract_answer_tag(text) or text
        match = ACTION_RE.search(scope.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        arg = match.group(2)
        if name == "done":
            return {"action": "done", "extras": [0.0]}
        if name in ROTATION_AXES:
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

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Remind the agent of the valid grammar; include the current view."""
        return (
            f"Unparseable. Use yaw/pitch/roll <signed N> or done. "
            f"Current orientation: {IMAGE_PLACEHOLDER}"
        )

    @staticmethod
    def sample_random_action(env_idx: int, rng: random.Random) -> str:
        """Sample a random rotation action (excludes done). E.g. ``"yaw 2"`` or ``"roll -1"``.

        ``@staticmethod`` so ``MentalRotationGraph.sample_action`` can call it
        without holding an env instance — keeps a single source of truth for
        the action-sampling distribution.
        """
        axis = rng.choice(list(ROTATION_AXES))
        multiplier = rng.choice([-3, -2, -1, 1, 2, 3])
        return f"{axis} {multiplier}"

