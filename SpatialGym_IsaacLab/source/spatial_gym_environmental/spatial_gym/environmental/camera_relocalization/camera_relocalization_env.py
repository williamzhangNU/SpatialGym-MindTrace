"""CameraRelocalization task — Env and VLMEnv for camera relocalization navigation."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils import (
    make_per_env_torch_generators,
    set_camera_view_from_env,
    to_uint8_rgb,
)
from spatial_gym.core.utils.answer_tag import extract_answer_tag
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from spatial_gym.environmental.constants import PoseState, YAW_ANGLES
from spatial_gym.environmental.utils.navigation import (
    apply_forward_tensor,
    build_adjacency_tensor,
)
from spatial_gym.environmental.utils.scene import (
    VisibilityData,
    WalkableData,
    configure_lighting,
    load_valid_states,
    load_variation,
    load_visibility_for_variation,
)

from .camera_relocalization_env_cfg import (
    CameraRelocalizationEnvCfg,
    CameraRelocalizationVLMEnvCfg,
)
from .camera_relocalization_metrics import CameraRelocalizationMetrics
from .constants import ACT_IDX, ACTION_RE, DIFFICULTY_MAX_STEPS
from .navigation_utils import sample_pair_for_tier


class CameraRelocalizationEnv(BaseSpatialEnv):
    """Camera Relocalization environment.

    The agent observes a goal viewpoint image and its current viewpoint,
    then issues discrete navigation actions to reach the goal camera pose.

    Navigation is on a 2-D grid with 4 cardinal yaw directions (90° resolution).
    Valid positions and difficulty-scored (init, goal) pairs are pre-computed
    offline via ``assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh``.

    Actions ``(N, 2)`` — ``[action_idx, multiplier]``:
        move_forward [N], turn_left, turn_right, turn_back, done.

    Per-variation walkable grid + visibility loaders live in
    :mod:`spatial_gym.environmental.utils.scene`; tensor-batched forward
    kinematics in :mod:`spatial_gym.environmental.utils.navigation`. This
    class only orchestrates the DirectRL hooks.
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
            filter_fn=lambda e: e.meta["difficulty_counts"][f"d{cfg.difficulty}"] > 0,
        )

        # Lighting presets are dataset-wide; mixing would contaminate envs.
        unique_entries = list({e.id: e for e in self._entries_per_env}.values())
        dataset_types = {e.meta.get("dataset_type", "") for e in unique_entries}
        if len(dataset_types) > 1:
            raise RuntimeError(
                f"Mixed dataset types {dataset_types}; manifest must be single-dataset."
            )

        cfg.scene.scene_asset.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths, random_choice=False,
        )

        # Dataset-driven lighting preset (dataset is uniform after the check above).
        configure_lighting(
            cfg, next(iter(dataset_types)), prim_prefix="CameraRelocalization",
        )

        super().__init__(cfg, render_mode, **kwargs)

        n, device = self.num_envs, self.device

        # STATE: agent SE(2) on the walkable grid.
        self._pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._yaw_idx = torch.zeros(n, device=device, dtype=torch.long)
        # Episode constants set in _reset_idx (goal pose + privileged metadata).
        self._goal_pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._goal_yaw_idx = torch.zeros(n, device=device, dtype=torch.long)

        self._goal_images = torch.zeros(
            n, cfg.camera_height, cfg.camera_width, 3,
            device=device, dtype=torch.uint8,
        )
        self._done_requested = torch.zeros(n, device=device, dtype=torch.bool)
        self._bfs_distance = torch.zeros(n, device=device, dtype=torch.long)

        # Per-variation data + padded adjacency stack for batched gather.
        self._var_data: dict[int, WalkableData] = {}
        self._visibility: dict[int, VisibilityData] = {}
        # Phase-1 omni-filtered + best-yaw states; FD-MC `sample_state` source.
        self._valid_states: dict[int, list[tuple[int, int, int]]] = {}
        self._grid_step: float = 0.25
        self._adj_t_stack, self._adj_offsets = self._preload_variations(unique_entries)

        self._yaw_angles = torch.tensor(YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env RNGs; repeats of one variation share a seed (same pair).
        self._pose_gens = make_per_env_torch_generators(self, "pose")

    def episode_info(self) -> dict:
        """Per-env privileged ground-truth captured at reset (read by metrics)."""
        return {
            "per_env": [
                {
                    "goal_pos": (
                        int(self._goal_pos_idx[i, 0].item()) * self._grid_step,
                        int(self._goal_pos_idx[i, 1].item()) * self._grid_step,
                    ),
                    "goal_yaw_idx": int(self._goal_yaw_idx[i].item()),
                    "bfs_distance": int(self._bfs_distance[i].item()),
                }
                for i in range(self.num_envs)
            ]
        }

    def create_metrics(self) -> CameraRelocalizationMetrics:
        """Factory: return Camera Relocalization metrics calculator."""
        return CameraRelocalizationMetrics()

    def create_vlm_env(self) -> CameraRelocalizationVLMEnv:
        """Factory: return the Camera Relocalization VLM env."""
        return CameraRelocalizationVLMEnv(self, CameraRelocalizationVLMEnvCfg())

    # -- Step hooks --

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Apply navigation action ``(N, 2) = [act, mult]``; blocked move → ``action_failed``."""
        act_idx = actions[:, 0].long()
        multiplier = actions[:, 1].long().clamp(min=0)

        is_move = act_idx == ACT_IDX["move_forward"]
        is_left = act_idx == ACT_IDX["turn_left"]
        is_right = act_idx == ACT_IDX["turn_right"]
        is_back = act_idx == ACT_IDX["turn_back"]
        self._done_requested = self._done_requested | (act_idx == ACT_IDX["done"])

        # Use pre-update yaw — move and turn are mutually exclusive per env.
        old_yaw = self._yaw_idx
        self._pos_idx, move_blocked, _, _ = apply_forward_tensor(
            self._pos_idx, old_yaw, multiplier, is_move,
            self._variation_ids, self._adj_t_stack, self._adj_offsets,
        )
        delta = is_left.long() - is_right.long() + 2 * is_back.long()
        self._yaw_idx = (old_yaw + delta) % 4

        return {"action_failed": move_blocked}

    def _apply_action(self) -> None:
        pass  # kinematics only — poses written by commit_states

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
        """Terminate on ``done``; truncate by episode length."""
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        pos_match = (self._pos_idx == self._goal_pos_idx).all(dim=1)
        yaw_match = self._yaw_idx == self._goal_yaw_idx
        self._step_info["success"] = terminated & pos_match & yaw_match

        fov_iou = torch.zeros(self.num_envs, device=self.device)
        for i in (terminated | truncated).nonzero(as_tuple=True)[0].tolist():
            vis = self._visibility.get(int(self._variation_ids[i].item()))
            if vis is not None:
                fov_iou[i] = vis.score(
                    self._pose_tuple(i, goal=True), self._pose_tuple(i),
                )
        self._step_info["extras"] = {"fov_iou": fov_iou}

        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal image, then set initial pose."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        tier = self.cfg.difficulty

        goals_list: list[list[int]] = []
        inits_list: list[list[int]] = []
        lens_list: list[int] = []
        for idx in env_ids:
            var_id = int(self._variation_ids[idx].item())
            pair = sample_pair_for_tier(
                self._var_data[var_id].pairs,
                tier, self._pose_gens[idx], self.device,
            )
            goals_list.append(pair["goal"])
            inits_list.append(pair["init"])
            lens_list.append(pair["L_opt"])

        goals_t = torch.tensor(goals_list, device=self.device, dtype=torch.long)
        inits_t = torch.tensor(inits_list, device=self.device, dtype=torch.long)
        lens_t = torch.tensor(lens_list, device=self.device, dtype=torch.long)

        self._bfs_distance[env_ids_t] = lens_t
        self._goal_pos_idx[env_ids_t] = goals_t[:, :2]
        self._goal_yaw_idx[env_ids_t] = goals_t[:, 2]

        # Pass 1: render goal viewpoints.
        self._pos_idx[env_ids_t] = self._goal_pos_idx[env_ids_t]
        self._yaw_idx[env_ids_t] = self._goal_yaw_idx[env_ids_t]
        self.commit_states(env_ids_t)
        self._sync_and_render()

        goal_rgb = to_uint8_rgb(self.scene["camera"].data.output["rgb"][..., :3])
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # Pass 2: set initial positions and render.
        self._pos_idx[env_ids_t] = inits_t[:, :2]
        self._yaw_idx[env_ids_t] = inits_t[:, 2]
        self.commit_states(env_ids_t)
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
            self._valid_states[var_id] = load_valid_states(entry, manifest_dir)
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

        Builds full ``(num_envs, 3)`` eye/target tensors and lets
        :func:`set_camera_view_from_env` slice with ``env_ids`` — the helper
        re-indexes per-env tensors by ``env_ids``, so the inputs must be in
        absolute env-order (passing pre-sliced rows + ``env_ids`` triggers
        out-of-bounds indexing when ``env_ids`` is a strict subset).

        Args:
            env_ids: Env indices to update. Defaults to all envs.
        """
        pos_x = self._pos_idx[:, 0].float() * self._grid_step
        pos_y = self._pos_idx[:, 1].float() * self._grid_step
        yaw = self._yaw_angles[self._yaw_idx]

        eye_local = torch.stack(
            [pos_x, pos_y, torch.full_like(pos_x, self.cfg.nav_height)], dim=-1,
        )
        target_local = eye_local.clone()
        target_local[:, 0] += torch.cos(yaw)
        target_local[:, 1] += torch.sin(yaw)

        set_camera_view_from_env(
            self.scene["camera"], self.scene.env_origins,
            eye_local=eye_local, target_local=target_local, env_ids=env_ids,
        )

    # -- State I/O --

    @property
    def variation_walkable_cells(self) -> dict[int, set[tuple[int, int]]]:
        """Per-variation walkable ``(ix, iy)`` cell sets."""
        return {var_id: data.cells for var_id, data in self._var_data.items()}

    @property
    def variation_valid_states(self) -> dict[int, list[tuple[int, int, int]]]:
        """Per-variation omni-filtered + best-yaw ``(ix, iy, yaw_idx)`` states.

        Source of truth for FD-MC init sampling — phase-1 already dropped
        dead-corner positions (``omni_vis < 150``) and picked ``argmax_y W_sums``
        as the canonical yaw per valid cell.
        """
        return dict(self._valid_states)

    def _pose_tuple(self, idx: int, *, goal: bool = False) -> tuple[int, int, int]:
        """Per-env ``(ix, iy, yaw_idx)`` for current pose (or goal if ``goal=True``)."""
        pos = self._goal_pos_idx if goal else self._pos_idx
        yaw = self._goal_yaw_idx if goal else self._yaw_idx
        return (int(pos[idx, 0].item()), int(pos[idx, 1].item()), int(yaw[idx].item()))

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[PoseState]:
        """Read per-env current ``(ix, iy, yaw_idx)`` as :class:`PoseState`."""
        return PoseState.from_tensors(
            {"pos_ix": self._pos_idx[:, 0], "pos_iy": self._pos_idx[:, 1],
             "yaw_idx": self._yaw_idx},
            self._to_env_ids(env_ids),
        )

    def set_states(
        self, states: Sequence[PoseState], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write ``(ix, iy, yaw_idx)`` into per-env state buffers (no sim flush)."""
        ids = self._to_env_ids(env_ids)
        packed = PoseState.to_tensors(states, self.device)
        self._pos_idx[ids, 0] = packed["pos_ix"]
        self._pos_idx[ids, 1] = packed["pos_iy"]
        self._yaw_idx[ids] = packed["yaw_idx"]

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Push the buffered pose to the camera."""
        ids = self._to_env_ids(env_ids)
        self._write_camera_poses(ids)


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class CameraRelocalizationVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Camera Relocalization — parses navigation text commands."""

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
        return super().get_system_prompt().format(step=self.env.cfg.move_step)

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``move_forward [N]`` / ``turn_left`` / ``turn_right`` / ``turn_back`` / ``done``.

        Multiplier is unsigned (backward motion not supported); defaults to 1.
        Returns ``{"action": None}`` on parse failure so the base can fall back
        to NOOP.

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
        rejected = info.get("action_failed")
        blocked = rejected is not None and bool(rejected[env_idx].item())
        blocked_note = "Your last move was blocked. " if blocked else ""
        return (
            f"{blocked_note}Step {step} — CURRENT view: {IMAGE_PLACEHOLDER} "
            "What is your next action?"
        )

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Remind the agent of the valid grammar; include the current view."""
        return (
            f"Unparseable. Use move_forward [N] / turn_left / turn_right / "
            f"turn_back / done. CURRENT view: {IMAGE_PLACEHOLDER}"
        )

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        """Sample a random navigation action (excludes done).

        Example: ``"move_forward 2"`` or ``"turn_left"``.
        """
        action = rng.choice([a for a in self.cfg.action_set if a != "done"])
        if action == "move_forward":
            multiplier = rng.choice([1, 2, 3])
            return action if multiplier == 1 else f"{action} {multiplier}"
        return action
