"""CameraRelocalization task — Env and VLMEnv for camera relocalization navigation."""

from __future__ import annotations

import random
import re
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
    DIFFICULTY_D_RANGES,
    DIR_MAP,
    DONE_IDX,
    FORWARD_DX,
    FORWARD_DY,
    FORWARD_IDX,
    TURN_DELTA,
    YAW_ANGLES,
)
from .navigation_utils import configure_lighting, load_walkable_data


class CameraRelocalizationEnv(BaseSpatialEnv):
    """Camera Relocalization environment.

    The agent observes a goal viewpoint image and its current viewpoint,
    then issues discrete navigation actions to reach the goal camera pose.

    Navigation is on a 2-D grid with 4 cardinal yaw directions (90° resolution).
    Valid positions and difficulty-scored (init, goal) pairs are pre-computed
    offline via ``assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh``.

    Actions ``(N, 2)`` — ``[action_idx, multiplier]``:
        noop, move_forward [N], turn_left, turn_right, turnaround, done.
    """

    cfg: CameraRelocalizationEnvCfg

    def __init__(
        self, cfg: CameraRelocalizationEnvCfg, render_mode: str | None = None, **kwargs,
    ) -> None:
        # Asset setup — build per-env flat list (repeats share the same entry).
        self._entries_per_env, usd_paths = select_and_flatten_assets(
            cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            group="scenes",
        )
        if not self._entries_per_env:
            raise RuntimeError(
                f"No scenes found in manifest {cfg.manifest!r}. "
                f"Run generate_camera_reloc_manifest.py to generate one."
            )

        # Validate difficulty availability (dedupe by id; AssetEntry holds an unhashable dict).
        unique_entries = {e.id: e for e in self._entries_per_env}.values()
        for entry in unique_entries:
            if entry.meta.get(f"d{cfg.difficulty}_count", 0) <= 0:
                raise RuntimeError(
                    f"Scene {entry.id} has no difficulty-{cfg.difficulty} pairs. "
                    f"Regenerate manifest or choose a different difficulty."
                )

        cfg.scene.scene_asset.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths, random_choice=False,
        )

        # Dataset-driven lighting preset (same for all variations in this run).
        dataset_type = self._entries_per_env[0].meta.get("dataset_type", "")
        configure_lighting(cfg, dataset_type)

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

        # Per-variation walkable grid (populated lazily from JSON on first reset).
        self._walkable_sets: dict[int, set[tuple[int, int]]] = {}
        self._adjacency: dict[int, dict[tuple[int, int], list[int]]] = {}
        self._precomputed_pairs: dict[int, list[dict]] = {}
        self._grid_step: float = 0.25

        # Precomputed yaw angle tensor.
        self._yaw_angles = torch.tensor(YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env reproducible RNGs (seeded per env, not per variation, so that
        # B repeats of the same scene sample different (init, goal) pairs).
        self._pose_gens = [
            torch.Generator(device=device).manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        """Per-env privileged info for metrics."""
        per_env = [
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
        return {"per_env": per_env}

    def create_metrics(self) -> CameraRelocalizationMetrics:
        """Factory: return Camera Relocalization metrics calculator."""
        return CameraRelocalizationMetrics()

    def create_vlm_env(self) -> CameraRelocalizationVLMEnv:
        """Factory: return the Camera Relocalization VLM env."""
        return CameraRelocalizationVLMEnv(self, CameraRelocalizationVLMEnvCfg())

    # -- Step hooks --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Apply navigation action: ``(N, 2)`` — ``[action_idx, multiplier]``."""
        self.actions = actions.clone()
        act_idx = actions[:, 0].long()
        multiplier = actions[:, 1].long()

        self._done_requested = act_idx == DONE_IDX
        self._move_blocked[:] = False

        for i in range(self.num_envs):
            a = int(act_idx[i].item())
            m = max(1, int(multiplier[i].item()))
            yaw = int(self._yaw_idx[i].item())

            if a == FORWARD_IDX:
                self._apply_forward(i, yaw, m)
            elif a in TURN_DELTA:
                self._yaw_idx[i] = (yaw + TURN_DELTA[a]) % 4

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
        """Terminated when agent issues ``done``; truncated by episode length.

        Success = ``done`` at the correct ``(x, y, yaw)`` state.
        """
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        pos_match = (self._pos_idx == self._goal_pos_idx).all(dim=1)
        yaw_match = self._yaw_idx == self._goal_yaw_idx
        self._step_info["success"] = terminated & pos_match & yaw_match

        # Per-step info passthrough for metrics.
        self._step_info["goal_pos"] = self._goal_pos_idx.float() * self._grid_step
        self._step_info["final_pos"] = self._pos_idx.float() * self._grid_step
        self._step_info["goal_yaw_idx"] = self._goal_yaw_idx
        self._step_info["final_yaw_idx"] = self._yaw_idx
        self._step_info["bfs_distance"] = self._bfs_distance

        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal image, then set initial camera pose."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        d_min, d_max = DIFFICULTY_D_RANGES[self.cfg.difficulty]

        init_pos_idx = torch.zeros(len(env_ids), 2, device=self.device, dtype=torch.long)
        init_yaw_idx = torch.zeros(len(env_ids), device=self.device, dtype=torch.long)

        for j, idx in enumerate(env_ids):
            var_id = int(self._variation_ids[idx].item())
            if var_id not in self._walkable_sets:
                self._load_walkable_grid(var_id)

            pair = self._sample_pair(var_id, d_min, d_max, self._pose_gens[idx])
            goal_ix, goal_iy, goal_yaw = pair["goal"]
            init_ix, init_iy, init_yaw = pair["init"]

            self._bfs_distance[idx] = pair["len"]
            self._goal_pos_idx[idx, 0] = goal_ix
            self._goal_pos_idx[idx, 1] = goal_iy
            self._goal_yaw_idx[idx] = goal_yaw
            init_pos_idx[j, 0] = init_ix
            init_pos_idx[j, 1] = init_iy
            init_yaw_idx[j] = init_yaw

        # Pass 1: render goal viewpoints.
        self._pos_idx[env_ids_t] = self._goal_pos_idx[env_ids_t]
        self._yaw_idx[env_ids_t] = self._goal_yaw_idx[env_ids_t]
        self._write_camera_poses(env_ids_t)
        self._sync_and_render()

        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # Pass 2: set initial positions and render.
        self._pos_idx[env_ids_t] = init_pos_idx
        self._yaw_idx[env_ids_t] = init_yaw_idx
        self._write_camera_poses(env_ids_t)
        self._sync_and_render()

        self._done_requested[env_ids_t] = False

    # -- Helpers --

    def _apply_forward(self, env_idx: int, yaw: int, steps: int) -> None:
        """Move forward by ``steps`` grid cells along the current yaw.

        Each forward unit crosses two adjacency edges (start→mid→end) to
        enforce the precomputed walkable topology; any blocked edge aborts
        the move and restores the original position.
        """
        orig_x = int(self._pos_idx[env_idx, 0].item())
        orig_y = int(self._pos_idx[env_idx, 1].item())
        var_id = int(self._variation_ids[env_idx].item())
        var_adj = self._adjacency.get(var_id, {})

        for _ in range(steps):
            dix, diy = FORWARD_DX[yaw], FORWARD_DY[yaw]
            cur_ix = int(self._pos_idx[env_idx, 0].item())
            cur_iy = int(self._pos_idx[env_idx, 1].item())
            d_idx = DIR_MAP.get((dix, diy))
            if d_idx is None:
                break
            mid_ix, mid_iy = cur_ix + dix, cur_iy + diy
            adj1 = var_adj.get((cur_ix, cur_iy))
            adj2 = var_adj.get((mid_ix, mid_iy))
            if (adj1 is not None and adj1[d_idx]
                    and adj2 is not None and adj2[d_idx]):
                self._pos_idx[env_idx, 0] = mid_ix + dix
                self._pos_idx[env_idx, 1] = mid_iy + diy
            else:
                self._pos_idx[env_idx, 0] = orig_x
                self._pos_idx[env_idx, 1] = orig_y
                self._move_blocked[env_idx] = True
                return

    def _sample_pair(
        self, var_id: int, d_min: float, d_max: float, generator: torch.Generator,
    ) -> dict:
        """Sample one (init, goal) pair with difficulty in ``[d_min, d_max]``.

        Falls back to the 100 pairs closest to the midpoint of the range if
        no precomputed pair lies inside the bracket.
        """
        precomputed = self._precomputed_pairs.get(var_id)
        if not precomputed:
            raise RuntimeError(
                f"No precomputed pairs for variation {var_id}. "
                f"Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
            )
        matching = [p for p in precomputed if d_min <= p["d"] <= d_max]
        if not matching:
            d_mid = (d_min + d_max) / 2
            matching = sorted(precomputed, key=lambda p: abs(p["d"] - d_mid))[:100]
        pi = int(torch.randint(
            0, len(matching), (1,), device=self.device, generator=generator,
        ).item())
        return matching[pi]

    def _load_walkable_grid(self, var_id: int) -> None:
        """Load preprocessed walkable grid + difficulty pairs for a variation."""
        entry = self._entries_per_env[var_id * self.cfg.num_repeats]
        manifest_dir = Path(self.cfg.manifest).parent

        def _resolve(raw: str) -> Path:
            p = Path(raw)
            return p if p.is_absolute() else (manifest_dir / p).resolve()

        data = load_walkable_data(
            _resolve(entry.meta.get("walkable_cells", "")),
            _resolve(entry.meta.get("difficulty_scores", "")),
        )
        self._walkable_sets[var_id] = data.cells
        self._adjacency[var_id] = data.adjacency
        self._precomputed_pairs[var_id] = data.pairs
        self._grid_step = data.step

        print(
            f"[CameraRelocalization] var {var_id}: "
            f"{len(data.cells)} walkable, {len(data.pairs)} pairs (step={data.step}m)"
        )

    def _write_camera_poses(self, env_ids: torch.Tensor | None = None) -> None:
        """Set TiledCamera world poses from current ``_pos_idx`` and ``_yaw_idx``.

        Args:
            env_ids: Env indices to update. Defaults to all envs.
        """
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids.long()

        origins = self.scene.env_origins[ids]
        pos_x = self._pos_idx[ids, 0].float() * self._grid_step
        pos_y = self._pos_idx[ids, 1].float() * self._grid_step
        yaw = self._yaw_angles[self._yaw_idx[ids]]

        eye = origins.clone()
        eye[:, 0] += pos_x
        eye[:, 1] += pos_y
        eye[:, 2] = origins[:, 2] + self.cfg.nav_height

        lookat = eye.clone()
        lookat[:, 0] += torch.cos(yaw)
        lookat[:, 1] += torch.sin(yaw)

        self.scene["camera"].set_world_poses_from_view(eye, lookat, env_ids=ids)


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class CameraRelocalizationVLMEnv(BaseVLMEnv):
    """VLM env for Camera Relocalization — parses navigation text commands."""

    cfg: CameraRelocalizationVLMEnvCfg

    _ACTION_RE = re.compile(
        r'\b(move_forward|turn_left|turn_right|turnaround|done|noop)\s*(\d+)?\b',
        re.IGNORECASE,
    )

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

    def parse_action(self, text: str) -> dict:
        """Parse ``move_forward [N]`` / ``turn_left`` / ... from VLM output.

        Example: ``"move_forward 3"`` → ``{"action": "move_forward", "multiplier": 3}``;
        ``"turn_left"`` → ``{"action": "turn_left", "multiplier": 1}``.

        Args:
            text: Raw VLM output string.

        Returns:
            Dict with ``"action"`` (str) and ``"multiplier"`` (int).
        """
        text = text.strip().lower()
        if "done" in text:
            return {"action": "done", "multiplier": 1}
        match = self._ACTION_RE.search(text)
        if match:
            action = match.group(1).lower()
            multiplier = int(match.group(2)) if match.group(2) else 1
            return {"action": action, "multiplier": multiplier}
        return {"action": "noop", "multiplier": 1}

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
        """Sample a random navigation action (excludes noop and done).

        Example: ``"move_forward"`` or ``"move_forward 2"``.
        """
        actions = [a for a in self.cfg.action_set if a not in ("noop", "done")]
        action = random.choice(actions)
        if action == "move_forward":
            multiplier = random.randint(1, 3)
            return action if multiplier == 1 else f"{action} {multiplier}"
        return action

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions to ``((N, 2) tensor, parsed_actions)``.

        Example: ``["move_forward 2", "turn_left"]`` →
        ``(tensor([[1, 2], [2, 1]]), ["move_forward", "turn_left"])``.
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
