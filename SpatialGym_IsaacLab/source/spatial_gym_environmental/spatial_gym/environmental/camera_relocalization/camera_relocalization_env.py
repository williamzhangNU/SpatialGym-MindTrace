"""CameraRelocalization task — Env and VLMEnv for camera relocalization navigation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .camera_relocalization_env_cfg import (
    CameraRelocalizationEnvCfg,
    CameraRelocalizationVLMEnvCfg,
)
from .camera_relocalization_metrics import CameraRelocalizationMetrics
from .constants import (
    ACT_IDX,
    ACTION_RE,
    DIFFICULTY_D_RANGES,
    DIFFICULTY_MAX_STEPS,
    YAW_ANGLES,
)
from .navigation_utils import (
    apply_forward_tensor,
    build_adjacency_tensor,
    sample_pair_in_range,
)
from .scene_utils import (
    VisibilityData,
    WalkableData,
    configure_lighting,
    load_variation,
    load_visibility_for_variation,
)


class CameraRelocalizationEnv(BaseSpatialEnv):
    """Camera Relocalization environment.

    The agent observes a goal viewpoint image and its current viewpoint,
    then issues discrete navigation actions to reach the goal camera pose.

    Navigation is on a 2-D grid with 4 cardinal yaw directions (90° resolution).
    Valid positions and difficulty-scored (init, goal) pairs are pre-computed
    offline via ``assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh``.

    Actions ``(N, 2)`` — ``[action_idx, multiplier]``:
        move_forward [N], turn_left, turn_right, turnaround, done.

    Per-variation walkable grid + visibility data live in
    :mod:`navigation_utils`; this class only orchestrates the DirectRL hooks.
    """

    cfg: CameraRelocalizationEnvCfg

    def __init__(
        self, cfg: CameraRelocalizationEnvCfg, render_mode: str | None = None, **kwargs,
    ) -> None:
        # Set per-difficulty step budget post hydra-overrides; refresh
        # episode_length_s so DirectRLEnv derives the right truncation.
        cfg.max_episode_steps = DIFFICULTY_MAX_STEPS[cfg.difficulty]
        cfg.episode_length_s = cfg.max_episode_steps * cfg.decimation * cfg.sim.dt

        self._entries_per_env, usd_paths = select_and_flatten_assets(
            cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            group="scenes",
        )
        if not self._entries_per_env:
            raise RuntimeError(f"No scenes found in manifest {cfg.manifest!r}.")

        # Lighting presets are dataset-wide; mixing would contaminate envs.
        unique_entries = list({e.id: e for e in self._entries_per_env}.values())
        dataset_types = {e.meta.get("dataset_type", "") for e in unique_entries}
        if len(dataset_types) > 1:
            raise RuntimeError(
                f"Mixed dataset types {dataset_types}; manifest must be single-dataset."
            )

        for entry in unique_entries:
            counts = entry.meta.get("difficulty_counts")
            if not counts:
                raise RuntimeError(
                    f"Manifest entry {entry.id} missing 'difficulty_counts'."
                )
            if counts.get(f"d{cfg.difficulty}", 0) <= 0:
                raise RuntimeError(
                    f"Scene {entry.id} has no d{cfg.difficulty} pairs."
                )

        cfg.scene.scene_asset.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths, random_choice=False,
        )

        # Dataset-driven lighting preset (dataset is uniform after the check above).
        configure_lighting(cfg, next(iter(dataset_types)))

        super().__init__(cfg, render_mode, **kwargs)

        n, device = self.num_envs, self.device

        # Navigation state: grid position (ix, iy) and yaw index [0–3].
        self._pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._yaw_idx = torch.zeros(n, device=device, dtype=torch.long)
        self._goal_pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._goal_yaw_idx = torch.zeros(n, device=device, dtype=torch.long)

        self._goal_images = torch.zeros(
            n, cfg.camera_height, cfg.camera_width, 3,
            device=device, dtype=torch.uint8,
        )
        self._done_requested = torch.zeros(n, device=device, dtype=torch.bool)
        self._bfs_distance = torch.zeros(n, device=device, dtype=torch.long)
        self._move_blocked = torch.zeros(n, device=device, dtype=torch.bool)

        # Per-variation data + padded adjacency stack for batched gather.
        self._var_data: dict[int, WalkableData] = {}
        self._visibility: dict[int, VisibilityData] = {}
        self._grid_step: float = 0.25
        self._adj_t_stack, self._adj_offsets = self._preload_variations(unique_entries)

        # Episode-info list; ``_get_dones`` mutates ``fov_iou`` in place so
        # the orchestrator's captured reference sees the final value.
        self._episode_info_per_env: list[dict] | None = None

        self._yaw_angles = torch.tensor(YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env RNGs; repeats of one variation share a seed (same pair).
        self._pose_gens = [
            torch.Generator(device=device).manual_seed(
                derive_seed(cfg.seed, "pose", self._variation_ids[i].item())
            )
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        """Per-env privileged info; ``_get_dones`` fills ``fov_iou`` at end."""
        per_env = [
            {
                "goal_pos": (
                    int(self._goal_pos_idx[i, 0].item()) * self._grid_step,
                    int(self._goal_pos_idx[i, 1].item()) * self._grid_step,
                ),
                "goal_yaw_idx": int(self._goal_yaw_idx[i].item()),
                "bfs_distance": int(self._bfs_distance[i].item()),
                "fov_iou": 0.0,
            }
            for i in range(self.num_envs)
        ]
        self._episode_info_per_env = per_env
        return {"per_env": per_env}

    def create_metrics(self) -> CameraRelocalizationMetrics:
        """Factory: return Camera Relocalization metrics calculator."""
        return CameraRelocalizationMetrics()

    def create_vlm_env(self) -> CameraRelocalizationVLMEnv:
        """Factory: return the Camera Relocalization VLM env."""
        return CameraRelocalizationVLMEnv(self, CameraRelocalizationVLMEnvCfg())

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Apply navigation action ``(N, 2) = [action_idx, multiplier]``.

        NOOP rows (index 0, parse-error fallback) leave state untouched
        because all is_move/is_left/is_right/is_around are False at index 0.
        """
        self.actions = actions.clone()
        act_idx = actions[:, 0].long()
        multiplier = actions[:, 1].long().clamp(min=0)

        is_move = act_idx == ACT_IDX["move_forward"]
        is_left = act_idx == ACT_IDX["turn_left"]
        is_right = act_idx == ACT_IDX["turn_right"]
        is_around = act_idx == ACT_IDX["turnaround"]
        # Accumulate: once an env requests `done`, the flag stays set until reset.
        self._done_requested = self._done_requested | (act_idx == ACT_IDX["done"])

        # Use pre-update yaw (move and turn are mutually exclusive per env).
        old_yaw = self._yaw_idx
        self._pos_idx, self._move_blocked = apply_forward_tensor(
            self._pos_idx, old_yaw, multiplier, is_move,
            self._variation_ids, self._adj_t_stack, self._adj_offsets,
        )

        # Update yaw via masked combine (only one branch (move/turn) active per env).
        delta = is_left.long() - is_right.long() + 2 * is_around.long()
        self._yaw_idx = (old_yaw + delta) % 4

        self._write_camera_poses()
        self._render_warmup()

    def _apply_action(self) -> None:
        pass  # kinematics only — poses written in _pre_physics_step

    def _get_observations(self) -> dict:
        """Always return [goal, current]: ``(N, 2, H, W, 3)``."""
        obs = super()._get_observations()  # (N, 1, H, W, 3)
        goal = self._goal_images.unsqueeze(1)  # (N, 1, H, W, 3)
        obs["image"] = torch.cat([goal, obs["image"]], dim=1)  # (N, 2, H, W, 3)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Placeholder reward (0)."""
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminate on ``done``; truncate by episode length. Fills ``fov_iou``."""
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        pos_match = (self._pos_idx == self._goal_pos_idx).all(dim=1)
        yaw_match = self._yaw_idx == self._goal_yaw_idx
        self._step_info["success"] = terminated & pos_match & yaw_match

        # Per-variation visibility dicts are uneven, so this loop stays Python.
        if self._episode_info_per_env is not None:
            ending = terminated | truncated
            for i in range(self.num_envs):
                if not bool(ending[i].item()):
                    continue
                vis = self._visibility.get(int(self._variation_ids[i].item()))
                if vis is None:
                    continue
                goal = (
                    int(self._goal_pos_idx[i, 0].item()),
                    int(self._goal_pos_idx[i, 1].item()),
                    int(self._goal_yaw_idx[i].item()),
                )
                final = (
                    int(self._pos_idx[i, 0].item()),
                    int(self._pos_idx[i, 1].item()),
                    int(self._yaw_idx[i].item()),
                )
                self._episode_info_per_env[i]["fov_iou"] = float(
                    vis.score(goal, final)
                )

        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal image, then set initial pose."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        d_min, d_max = DIFFICULTY_D_RANGES[self.cfg.difficulty]

        goals_list: list[list[int]] = []
        inits_list: list[list[int]] = []
        lens_list: list[int] = []
        for idx in env_ids:
            var_id = int(self._variation_ids[idx].item())
            pair = sample_pair_in_range(
                self._var_data[var_id].pairs,
                d_min, d_max, self._pose_gens[idx], self.device,
            )
            goals_list.append(pair["goal"])
            inits_list.append(pair["init"])
            lens_list.append(pair["len"])

        goals_t = torch.tensor(goals_list, device=self.device, dtype=torch.long)
        inits_t = torch.tensor(inits_list, device=self.device, dtype=torch.long)
        lens_t = torch.tensor(lens_list, device=self.device, dtype=torch.long)

        self._bfs_distance[env_ids_t] = lens_t
        self._goal_pos_idx[env_ids_t] = goals_t[:, :2]
        self._goal_yaw_idx[env_ids_t] = goals_t[:, 2]

        # Pass 1: render goal viewpoints.
        self._pos_idx[env_ids_t] = self._goal_pos_idx[env_ids_t]
        self._yaw_idx[env_ids_t] = self._goal_yaw_idx[env_ids_t]
        self._write_camera_poses(env_ids_t)
        self._sync_and_render()

        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # Pass 2: set initial positions and render.
        self._pos_idx[env_ids_t] = inits_t[:, :2]
        self._yaw_idx[env_ids_t] = inits_t[:, 2]
        self._write_camera_poses(env_ids_t)
        self._sync_and_render()

        self._done_requested[env_ids_t] = False

    # -- Helpers --

    def _preload_variations(
        self, unique_entries: list,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load all variations and build padded ``(V, max_W, max_H, 4)`` stack."""
        manifest_dir = Path(self.cfg.manifest).parent
        per_var_adj: dict[int, tuple[torch.Tensor, tuple[int, int]]] = {}

        for var_id, entry in enumerate(unique_entries):
            wd = load_variation(entry, manifest_dir)
            self._var_data[var_id] = wd
            self._grid_step = wd.step
            vis = load_visibility_for_variation(entry, manifest_dir)
            if vis is not None:
                self._visibility[var_id] = vis
            per_var_adj[var_id] = build_adjacency_tensor(wd, self.device)

        assert len(unique_entries) == self.cfg.num_variations

        V = self.cfg.num_variations
        max_W = max(t.shape[0] for t, _ in per_var_adj.values())
        max_H = max(t.shape[1] for t, _ in per_var_adj.values())
        stack = torch.zeros((V, max_W, max_H, 4), dtype=torch.bool, device=self.device)
        offsets = torch.zeros((V, 2), dtype=torch.long, device=self.device)
        for var_id, (t, off) in per_var_adj.items():
            stack[var_id, :t.shape[0], :t.shape[1]] = t
            offsets[var_id] = torch.tensor(off, dtype=torch.long, device=self.device)

        return stack, offsets

    def _write_camera_poses(self, env_ids: torch.Tensor | None = None) -> None:
        """Set TiledCamera world poses from current ``_pos_idx`` and ``_yaw_idx``.

        Args:
            env_ids: Env indices to update. Defaults to all envs.
        """
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None else env_ids.long()
        )

        origins = self.scene.env_origins[ids]
        pos_x = self._pos_idx[ids, 0].float() * self._grid_step
        pos_y = self._pos_idx[ids, 1].float() * self._grid_step
        yaw = self._yaw_angles[self._yaw_idx[ids]]

        eye = origins.clone()
        eye[:, :2] += torch.stack([pos_x, pos_y], dim=-1)
        eye[:, 2] = origins[:, 2] + self.cfg.nav_height

        lookat = eye.clone()
        lookat[:, 0] += torch.cos(yaw)
        lookat[:, 1] += torch.sin(yaw)

        self.scene["camera"].set_world_poses_from_view(eye, lookat, env_ids=ids)


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class CameraRelocalizationVLMEnv(BaseVLMEnv):
    """VLM env for Camera Relocalization — parses navigation text commands.

    Uses base ``get_fail_prompt``: when the agent's last reply was
    unparseable, the orchestrator's ``_build_user_content`` fallback (no
    ``<IMAGE>`` placeholders → append all images first, then text)
    ensures the agent still sees the current view. Matches the
    mental_rotation / spatial_relation / active_closure precedent.
    """

    cfg: CameraRelocalizationVLMEnvCfg

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Step 0: both ``[goal, current]``; step N: ``[current]`` only."""
        all_images = super()._extract_images(obs)  # [[goal, current], ...]
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        """Format system prompt with task-specific values."""
        return self.cfg.system_prompt_template.format(step=self.env.cfg.move_step)

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``move_forward [N]`` / ``turn_left`` / ``turn_right`` / ``turnaround`` / ``done``.

        Multiplier is unsigned (backward motion not supported); defaults to 1.
        Returns ``{"action": None}`` on parse failure so the base can fall back
        to NOOP.
        """
        match = ACTION_RE.search(text.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        arg = match.group(2)
        if name == "done":
            return {"action": "done", "extras": [1.0]}
        multiplier = int(arg) if arg else 1
        return {"action": name, "extras": [float(multiplier)]}

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format text prompt with ``<IMAGE>`` placeholders.

        Step 0 (2 images): goal + current.
        Step N (1 image): current view only, with a blocked-note if the last
        move was blocked.
        """
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"GOAL (target to match): {IMAGE_PLACEHOLDER} "
                f"CURRENT (your view): {IMAGE_PLACEHOLDER} "
                "What is your first action?"
            )
        blocked = bool(self.env._move_blocked[env_idx].item())
        blocked_note = "Your last move was blocked. " if blocked else ""
        return (
            f"{blocked_note}Step {step} — CURRENT view: {IMAGE_PLACEHOLDER} "
            "What is your next action?"
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random navigation action (excludes done).

        Example: ``"move_forward 2"`` or ``"turn_left"``.
        """
        action = self._rng.choice([a for a in self.cfg.action_set if a != "done"])
        if action == "move_forward":
            multiplier = self._rng.choice([1, 2, 3])
            return action if multiplier == 1 else f"{action} {multiplier}"
        return action
