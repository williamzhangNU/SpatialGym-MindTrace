"""CameraReloc task — Env and VLMEnv for camera relocalization navigation."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

import torch
import isaaclab.sim as sim_utils

from spatial_gym.core import AssetEntry, BaseSpatialEnv, BaseVLMEnv, select_and_flatten_assets
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from spatial_gym.core.utils.seed import derive_seed
from .camera_relocalization_metrics import CameraRelocMetrics
from .camera_relocalization_env_cfg import CameraRelocEnvCfg, CameraRelocVLMEnvCfg
from .constants import (
    _DIFFICULTY_D_RANGES,
    _YAW_ANGLES,
    _FORWARD_DX,
    _FORWARD_DY,
    _FORWARD,
    _SUBMIT,
    _TURN_DELTA,
    _DIR_MAP,
)


class CameraRelocEnv(BaseSpatialEnv):
    """Camera Relocalization environment.

    The agent observes a goal viewpoint image and its current viewpoint,
    then uses discrete navigation actions to reach the goal camera pose.

    Navigation is on a 2-D grid with 4 cardinal yaw directions (90° resolution).
    Valid positions are pre-computed from walkable_cells.json.
    Difficulty is based on D score combining path length and FOV overlap.

    Actions:
        noop, move_forward, turn_left (90°), turn_right (90°),
        turnaround (180°), submit
    """

    cfg: CameraRelocEnvCfg

    def __init__(self, cfg: CameraRelocEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        if not cfg.manifest or not Path(cfg.manifest).is_file():
            raise RuntimeError(
                f"CameraReloc requires a manifest JSON: got env.manifest={cfg.manifest!r}. "
                f"Pass via Hydra override, e.g. env.manifest=/path/to/manifest.json. "
                f"Generate one with assets/utils/camera_relocalization/generate_camera_reloc_manifest.py."
            )

        entries: list[AssetEntry] = select_and_flatten_assets(
            cfg.manifest,
            group="scenes",
            filter_fn=lambda e: e.meta.get(f"d{cfg.difficulty}_count", 0) > 0,
        )
        if not entries:
            raise RuntimeError(
                f"No scenes with difficulty {cfg.difficulty} found in manifest {cfg.manifest!r}. "
                f"Run generate_camera_reloc_manifest.py to regenerate the manifest."
            )

        # Build per-env USD list: K scenes × B repeats
        k, b = cfg.num_variations, cfg.num_repeats
        usd_paths = [entries[i % len(entries)].usd for i in range(k) for _ in range(b)]

        cfg.scene.scene_asset.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths, random_choice=False,
        )
        cfg.scene.camera.width = cfg.camera_width
        cfg.scene.camera.height = cfg.camera_height

        super().__init__(cfg, render_mode, **kwargs)

        n, device = self.num_envs, self.device

        # Per-variation asset entries for metadata access (walkable_cells, difficulty_scores)
        self._asset_entries: dict[int, AssetEntry] = {
            i: entries[i % len(entries)] for i in range(k)
        }

        # Navigation state: grid position (ix, iy) and yaw index [0–3]
        # Actual local position = pos_idx * move_step
        self._pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._yaw_idx = torch.zeros(n, device=device, dtype=torch.long)
        self._goal_pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._goal_yaw_idx = torch.zeros(n, device=device, dtype=torch.long)

        self._goal_images = torch.zeros(
            n, cfg.camera_height, cfg.camera_width, 3,
            device=device, dtype=torch.uint8,
        )
        self._is_reset = torch.zeros(n, device=device, dtype=torch.bool)
        self._submit_requested = torch.zeros(n, device=device, dtype=torch.bool)
        self._bfs_distance = torch.zeros(n, device=device, dtype=torch.long)
        self._move_blocked = torch.zeros(n, device=device, dtype=torch.bool)

        # Per-variation walkable grid (populated lazily; also serves as loaded-flag)
        self._walkable_sets: dict[int, set[tuple[int, int]]] = {}
        # Per-variation adjacency: (ix, iy) → [east, north, west, south] (0/1)
        self._adjacency: dict[int, dict[tuple[int, int], list[int]]] = {}
        # Per-variation pre-computed difficulty pairs (from difficulty_scores.json)
        self._precomputed_pairs: dict[int, list[dict]] = {}
        # Grid cell size in metres (loaded from walkable_cells.json; 0.25m for our scenes)
        # move_forward advances 2 grid cells = 0.5m physical distance
        self._grid_step: float = 0.25

        # Precomputed yaw angle tensor
        self._yaw_angles = torch.tensor(_YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env reproducible RNGs (CPU generators — used for index sampling, not tensor ops)
        self._pose_gens = [
            torch.Generator(device="cpu").manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(n)
        ]

    def episode_info(self) -> dict:
        """Per-env privileged info for metrics.

        Called once after reset by the orchestrator. Only returns static
        episode data (goal position, BFS distance). Final agent state is
        available in the trajectory's last turn record via _step_info.
        """
        per_env = []
        for i in range(self.num_envs):
            per_env.append({
                "goal_pos": (
                    int(self._goal_pos_idx[i, 0].item()) * self._grid_step,
                    int(self._goal_pos_idx[i, 1].item()) * self._grid_step,
                ),
                "goal_yaw_idx": int(self._goal_yaw_idx[i].item()),
                "bfs_distance": int(self._bfs_distance[i].item()),
            })
        return {"per_env": per_env}

    def create_metrics(self) -> CameraRelocMetrics:
        """Factory: return Camera Relocalization metrics calculator."""
        return CameraRelocMetrics()

    def create_vlm_env(self) -> CameraRelocVLMEnv:
        """Factory: return the Camera Relocalization VLM env."""
        return CameraRelocVLMEnv(self, CameraRelocVLMEnvCfg())

    # ── Step hooks ─────────────────────────────────────────────────────────────

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Apply navigation action: translation with walkability check, or rotation."""
        self.actions = actions.clone()
        act = actions[:, 0].long()  # (N,)

        self._submit_requested = act == _SUBMIT

        self._move_blocked[:] = False
        for i in range(self.num_envs):
            a = int(act[i].item())
            yaw = int(self._yaw_idx[i].item())

            if a == _FORWARD:
                dix, diy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
                cur_ix = int(self._pos_idx[i, 0].item())
                cur_iy = int(self._pos_idx[i, 1].item())
                var_id = int(self._variation_ids[i].item())
                var_adj = self._adjacency.get(var_id, {})

                # 2-cell move: check both steps pass adjacency
                d_idx = _DIR_MAP.get((dix, diy))
                if d_idx is not None:
                    mid_ix, mid_iy = cur_ix + dix, cur_iy + diy
                    adj1 = var_adj.get((cur_ix, cur_iy))
                    adj2 = var_adj.get((mid_ix, mid_iy))
                    if (adj1 is not None and adj1[d_idx]
                            and adj2 is not None and adj2[d_idx]):
                        self._pos_idx[i, 0] = mid_ix + dix
                        self._pos_idx[i, 1] = mid_iy + diy
                    else:
                        self._move_blocked[i] = True

            elif a in _TURN_DELTA:
                self._yaw_idx[i] = (yaw + _TURN_DELTA[a]) % 4

        self._write_camera_poses()
        # Brief warmup for RTX path tracing convergence after camera move
        self._render_warmup()

    def _get_observations(self) -> dict:
        """Return [goal, current] on reset turn, [current] otherwise."""
        camera_rgb = self.scene["camera"].data.output["rgb"][..., :3]

        images: list[list[torch.Tensor]] = []
        for i in range(self.num_envs):
            if self._is_reset[i]:
                images.append([self._goal_images[i], camera_rgb[i]])
                self._is_reset[i] = False
            else:
                images.append([camera_rgb[i]])

        return {"policy": torch.zeros(self.num_envs, 1, device=self.device), "image": images}

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._submit_requested.clone()
        truncated = self.episode_length_buf >= self.max_episode_length

        # Success: submitted at the correct (x, y, yaw) state
        pos_match = (self._pos_idx == self._goal_pos_idx).all(dim=1)
        yaw_match = (self._yaw_idx == self._goal_yaw_idx)
        self._step_info["success"] = terminated & pos_match & yaw_match

        # Episode info for metrics (available on terminated/truncated envs)
        self._step_info["goal_pos"] = self._goal_pos_idx.float() * self._grid_step
        self._step_info["final_pos"] = self._pos_idx.float() * self._grid_step
        self._step_info["goal_yaw_idx"] = self._goal_yaw_idx
        self._step_info["final_yaw_idx"] = self._yaw_idx
        self._step_info["bfs_distance"] = self._bfs_distance

        return terminated, truncated

    # ── Reset ──────────────────────────────────────────────────────────────────

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal image, then set initial camera pose."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        d_min, d_max = _DIFFICULTY_D_RANGES[self.cfg.difficulty]

        # Per-env initial state storage
        init_pos_idx = torch.zeros(len(env_ids), 2, device=self.device, dtype=torch.long)
        init_yaw_idx = torch.zeros(len(env_ids), device=self.device, dtype=torch.long)

        for j, idx in enumerate(env_ids):
            var_id = int(self._variation_ids[idx].item())
            gen = self._pose_gens[idx]

            # Build walkable grid for this variation on first use
            if var_id not in self._walkable_sets:
                self._load_walkable_grid(var_id)

            # ── Sample (goal, init) pair ──────────────────────────────────────
            precomputed = self._precomputed_pairs.get(var_id)
            if not precomputed:
                raise RuntimeError(
                    f"No precomputed pairs for variation {var_id}. "
                    f"Run the preprocessing pipeline first: "
                    f"assets/utils/camera_relocalization/run_preprocess.sh"
                )

            matching = [p for p in precomputed if d_min <= p["d"] <= d_max]
            if not matching:
                # Fallback: find closest D score to midpoint
                d_mid = (d_min + d_max) / 2
                matching = sorted(precomputed, key=lambda p: abs(p["d"] - d_mid))[:100]

            pi = int(torch.randint(len(matching), (1,), generator=gen).item())
            pair = matching[pi]
            goal_ix, goal_iy, goal_yaw = pair["goal"]
            init_ix, init_iy, init_yaw = pair["init"]
            bfs_dist = pair["len"]

            self._bfs_distance[idx] = bfs_dist
            self._goal_pos_idx[idx, 0] = goal_ix
            self._goal_pos_idx[idx, 1] = goal_iy
            self._goal_yaw_idx[idx] = goal_yaw
            init_pos_idx[j, 0] = init_ix
            init_pos_idx[j, 1] = init_iy
            init_yaw_idx[j] = init_yaw

        # ── Pass 1: render goal viewpoints ─────────────────────────────────────
        self._pos_idx[env_ids_t] = self._goal_pos_idx[env_ids_t]
        self._yaw_idx[env_ids_t] = self._goal_yaw_idx[env_ids_t]
        self._write_camera_poses(env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

        goal_rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = goal_rgb[env_ids_t]

        # ── Pass 2: set initial positions and render ────────────────────────────
        self._pos_idx[env_ids_t] = init_pos_idx
        self._yaw_idx[env_ids_t] = init_yaw_idx
        self._write_camera_poses(env_ids_t)
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

        self._submit_requested[env_ids_t] = False
        self._is_reset[env_ids_t] = True

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _load_walkable_grid(self, var_id: int) -> None:
        """Load pre-computed walkable grid and difficulty pairs for a variation.

        Reads walkable_cells.json and difficulty_scores.json from the paths stored
        in the manifest entry's meta fields. Raises RuntimeError if either file is
        missing — scenes must be preprocessed before runtime use.

        Args:
            var_id: Variation index.
        """
        entry = self._asset_entries[var_id]
        manifest_dir = Path(self.cfg.manifest).parent

        def _resolve(raw: str) -> Path:
            p = Path(raw)
            return p if p.is_absolute() else (manifest_dir / p).resolve()

        walkable_path = _resolve(entry.meta.get("walkable_cells", ""))
        diff_path = _resolve(entry.meta.get("difficulty_scores", ""))

        if not walkable_path.exists():
            raise RuntimeError(
                f"walkable_cells.json not found for variation {var_id}: {walkable_path}. "
                f"Run the preprocessing pipeline: "
                f"assets/utils/camera_relocalization/run_preprocess.sh"
            )
        if not diff_path.exists():
            raise RuntimeError(
                f"difficulty_scores.json not found for variation {var_id}: {diff_path}. "
                f"Run the preprocessing pipeline: "
                f"assets/utils/camera_relocalization/run_preprocess.sh"
            )

        with open(walkable_path) as f:
            wdata = json.load(f)
        with open(diff_path) as f:
            diff_data = json.load(f)

        file_step = wdata["step"]
        self._grid_step = file_step

        # Scene cells are in scene-local coordinates (NOT world/env-relative).
        # _write_camera_poses computes: eye = env_origin + pos_idx * step,
        # so pos_idx must stay in scene-local frame — no ox_shift subtraction.
        scene_cells = {(c[0], c[1]) for c in wdata["cells"]}
        adjacency: dict[tuple[int, int], list[int]] = {
            (int(k.split(",")[0]), int(k.split(",")[1])): v
            for k, v in wdata.get("adjacency", {}).items()
        }

        self._walkable_sets[var_id] = scene_cells
        self._adjacency[var_id] = adjacency

        raw_pairs = diff_data.get("pairs", [])
        self._precomputed_pairs[var_id] = [
            {
                "goal": [p["goal"][0], p["goal"][1], p["goal"][2]],
                "init": [p["init"][0], p["init"][1], p["init"][2]],
                "d": p["d"],
                "len": p["len"],
                "turns": p.get("turns", 0),
            }
            for p in raw_pairs
        ]

        print(
            f"[CameraReloc] Variation {var_id}: {len(self._walkable_sets[var_id])} walkable, "
            f"{len(raw_pairs)} pairs (step={file_step}m)"
        )

    def _write_camera_poses(self, env_ids: torch.Tensor | None = None) -> None:
        """Set TiledCamera world poses from current _pos_idx and _yaw_idx.

        Args:
            env_ids: Env indices to update. Defaults to all envs.
        """
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids.long()

        origins = self.scene.env_origins[ids]          # (M, 3)
        pos_x = self._pos_idx[ids, 0].float() * self._grid_step     # (M,)
        pos_y = self._pos_idx[ids, 1].float() * self._grid_step     # (M,)
        yaw = self._yaw_angles[self._yaw_idx[ids]]     # (M,)

        h = self.cfg.nav_height
        eye = origins.clone()
        eye[:, 0] += pos_x
        eye[:, 1] += pos_y

        eye[:, 2] = origins[:, 2] + h

        # Lookat: one unit forward (horizontal view)
        lookat = eye.clone()
        lookat[:, 0] += torch.cos(yaw)
        lookat[:, 1] += torch.sin(yaw)

        self.scene["camera"].set_world_poses_from_view(eye, lookat, env_ids=ids)


# ── VLM Env ────────────────────────────────────────────────────────────────────


class CameraRelocVLMEnv(BaseVLMEnv):
    """VLM env for Camera Relocalization — parses navigation text commands."""

    cfg: CameraRelocVLMEnvCfg

    _ACTION_RE = re.compile(
        r'\b(move_forward'
        r'|turn_left|turn_right|turnaround|submit|noop)\b',
        re.IGNORECASE,
    )

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template.format(step=self.env.cfg.move_step)

    def parse_action(self, text: str) -> dict:
        """Extract action keyword from VLM response.

        Args:
            text: Raw VLM output string.

        Returns:
            Dict with ``"action"`` key (valid action string).
        """
        text = text.strip().lower()
        if "submit" in text:
            return {"action": "submit"}
        match = self._ACTION_RE.search(text)
        if match:
            return {"action": match.group(1).lower()}
        return {"action": "noop"}

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format step prompt with IMAGE placeholders.

        Reset turn (step 0): two images — goal then current.
        Later steps: one image — current.
        """
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"GOAL (target to match): {IMAGE_PLACEHOLDER} "
                f"CURRENT (your view): {IMAGE_PLACEHOLDER} "
                "What is your first action?"
            )
        blocked = bool(self.env._move_blocked[env_idx].item())
        blocked_note = "Your last move_forward was blocked by a wall or furniture. Try turning first. " if blocked else ""
        return (
            f"{blocked_note}Step {step} — CURRENT view: {IMAGE_PLACEHOLDER} "
            "What is your next action to reach the goal viewpoint?"
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random non-submit, non-noop action."""
        return random.choice([
            "move_forward",
            "turn_left", "turn_right", "turnaround",
        ])
