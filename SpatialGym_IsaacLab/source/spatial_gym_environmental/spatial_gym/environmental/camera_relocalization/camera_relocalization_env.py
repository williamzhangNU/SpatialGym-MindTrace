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
    DIR_MAP,
    FORWARD_DX,
    FORWARD_DY,
    TURN_DELTA,
    YAW_ANGLES,
)
from .navigation_utils import (
    VisibilityData,
    configure_lighting,
    load_visibility,
    load_walkable_data,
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
    """

    cfg: CameraRelocalizationEnvCfg

    def __init__(
        self, cfg: CameraRelocalizationEnvCfg, render_mode: str | None = None, **kwargs,
    ) -> None:
        # Per-difficulty step budget — set after hydra CLI overrides apply, then
        # refresh episode_length_s so DirectRLEnv derives the right truncation.
        cfg.max_episode_steps = DIFFICULTY_MAX_STEPS[cfg.difficulty]
        cfg.episode_length_s = cfg.max_episode_steps * cfg.decimation * cfg.sim.dt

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
        self._visibility: dict[int, VisibilityData] = {}
        self._grid_step: float = 0.25

        # Mutable per-env info dicts — returned by ``episode_info`` and mutated
        # in-place by ``_get_dones`` so the orchestrator's captured reference
        # reflects end-of-episode fov_iou at metrics.compute time. Initialised
        # lazily on the first ``episode_info`` call.
        self._episode_info_per_env: list[dict] | None = None

        self._yaw_angles = torch.tensor(YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env reproducible RNGs (seeded per env, not per variation, so that
        # B repeats of the same scene sample different (init, goal) pairs).
        self._pose_gens = [
            torch.Generator(device=device).manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        """Per-env privileged info for metrics.

        The returned ``per_env`` list is stored on ``self`` and mutated in
        place by :meth:`_get_dones` when an episode ends, so the orchestrator
        (which captures this reference once at reset) sees the final
        ``fov_iou`` at ``metrics.compute`` time. ``fov_iou`` starts at 0.0
        and is filled only for envs whose episode terminates or truncates.
        """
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
        """Apply navigation action: ``(N, 2)`` — ``[action_idx, multiplier]``.

        NOOP rows (index 0, from parse-error fallback) leave state untouched.
        """
        self.actions = actions.clone()
        act_idx = actions[:, 0].long()
        multiplier = actions[:, 1].long()

        self._done_requested = act_idx == ACT_IDX["done"]
        self._move_blocked[:] = False

        for i in range(self.num_envs):
            a = int(act_idx[i].item())
            yaw = int(self._yaw_idx[i].item())

            if a == ACT_IDX["move_forward"]:
                self._apply_forward(i, yaw, int(multiplier[i].item()))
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

        Success = ``done`` at the correct ``(x, y, yaw)`` state. For envs whose
        episode ends this step, writes ``fov_iou`` into the per-env dicts
        returned by :meth:`episode_info` (mutation visible to the orchestrator
        via the captured reference).
        """
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        pos_match = (self._pos_idx == self._goal_pos_idx).all(dim=1)
        yaw_match = self._yaw_idx == self._goal_yaw_idx
        self._step_info["success"] = terminated & pos_match & yaw_match

        # Write fov_iou into the per-env info dicts for ending envs. Uses the
        # mutable-reference pattern: the orchestrator captured this list once
        # at reset, so the in-place mutation propagates to metrics.compute.
        if self._episode_info_per_env is not None:
            ending = terminated | truncated
            ious = self._compute_fov_iou(ending)
            for i in range(self.num_envs):
                if bool(ending[i].item()):
                    self._episode_info_per_env[i]["fov_iou"] = float(ious[i].item())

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
        """Sample one (init, goal) pair with difficulty in ``[d_min, d_max)``.

        Half-open bracket matches ``DIFFICULTY_D_RANGES`` and the
        ``count_d{N}`` partitioning in ``precompute_difficulty.py`` so a pair
        at exactly ``d_max`` (e.g. ``d=2.0``) is counted in only one tier.

        Falls back to the 100 pairs closest to the midpoint of the range if
        no precomputed pair lies inside the bracket.
        """
        precomputed = self._precomputed_pairs.get(var_id)
        if not precomputed:
            raise RuntimeError(
                f"No precomputed pairs for variation {var_id}. "
                f"Run assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh"
            )
        matching = [p for p in precomputed if d_min <= p["d"] < d_max]
        if not matching:
            d_mid = (d_min + d_max) / 2
            matching = sorted(precomputed, key=lambda p: abs(p["d"] - d_mid))[:100]
        pi = int(torch.randint(
            0, len(matching), (1,), device=self.device, generator=generator,
        ).item())
        return matching[pi]

    def _load_walkable_grid(self, var_id: int) -> None:
        """Load preprocessed walkable grid, difficulty pairs, and visibility table."""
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

        # Visibility table for the fov_iou metric. Optional so older manifests
        # without the field still load; fov_iou defaults to 0 in that case.
        vis_raw = entry.meta.get("visibility", "")
        if vis_raw:
            self._visibility[var_id] = load_visibility(_resolve(vis_raw))

        print(
            f"[CameraRelocalization] var {var_id}: "
            f"{len(data.cells)} walkable, {len(data.pairs)} pairs (step={data.step}m)"
        )

    def _compute_fov_iou(self, ending: torch.Tensor) -> torch.Tensor:
        """Weighted-FOV IOU between final and goal states for ending envs.

        Looks up the preprocessed pairwise overlap table; non-ending envs and
        variations without a loaded visibility table get ``0.0``.

        Args:
            ending: Bool mask of envs whose episode terminates or truncates.

        Returns:
            Tensor of shape ``(num_envs,)``, ``float32``, values in ``[0, 1]``.
        """
        iou = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        for i in range(self.num_envs):
            if not bool(ending[i].item()):
                continue
            var_id = int(self._variation_ids[i].item())
            vis = self._visibility.get(var_id)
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
            iou[i] = vis.weighted_iou(goal, final)
        return iou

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
