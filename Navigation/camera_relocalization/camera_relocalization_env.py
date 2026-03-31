"""CameraReloc task — Env and VLMEnv for camera relocalization navigation."""

from __future__ import annotations

import math
import re
import random
from collections import deque, defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
import isaaclab.sim as sim_utils

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER
from spatial_gym.core.utils.seed import derive_seed
from .camera_relocalization_env_cfg import (
    CameraRelocEnvCfg,
    CameraRelocVLMEnvCfg,
    _DIFFICULTY_RANGES,
    _YAW_ANGLES,
    _FORWARD_DX,
    _FORWARD_DY,
)

# ── Action indices (must match CameraRelocVLMEnvCfg.action_set order) ─────────
_NOOP = 0
_FORWARD = 1
_BACKWARD = 2
_STRAFE_LEFT = 3
_STRAFE_RIGHT = 4
_TURN_LEFT = 5
_TURN_RIGHT = 6
_TURNAROUND = 7
_SUBMIT = 8

# Yaw index delta for rotation actions (mod 4)
_TURN_DELTA: dict[int, int] = {_TURN_LEFT: 1, _TURN_RIGHT: -1, _TURNAROUND: 2}

# Strafe directions per yaw_idx (perpendicular to forward)
# strafe_left = "left" = forward rotated 90° CCW = yaw_idx+1
# strafe_right = "right" = forward rotated 90° CW = yaw_idx-1
_STRAFE_LEFT_DX  = [_FORWARD_DX[(y + 1) % 4] for y in range(4)]  # [0,-1,0,1]
_STRAFE_LEFT_DY  = [_FORWARD_DY[(y + 1) % 4] for y in range(4)]  # [1,0,-1,0]
_STRAFE_RIGHT_DX = [_FORWARD_DX[(y - 1) % 4] for y in range(4)]  # [0,1,0,-1]
_STRAFE_RIGHT_DY = [_FORWARD_DY[(y - 1) % 4] for y in range(4)]  # [-1,0,1,0]


class CameraRelocEnv(BaseSpatialEnv):
    """Camera Relocalization environment.

    The agent observes a goal viewpoint image and its current viewpoint,
    then uses discrete navigation actions to reach the goal camera pose.

    Navigation is on a 2-D grid with 4 cardinal yaw directions (90° resolution).
    Valid positions are pre-computed per variation via downward raycasting.
    Initial positions are guaranteed BFS-reachable from the goal in exactly
    difficulty-range steps.

    Actions:
        noop, move_forward, move_backward, strafe_left, strafe_right,
        turn_left (90°), turn_right (90°), turnaround (180°), submit
    """

    cfg: CameraRelocEnvCfg

    def __init__(self, cfg: CameraRelocEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        assert cfg.scene_usds, "CameraRelocEnvCfg.scene_usds must be a non-empty list"

        # Build per-env USD list: K scenes × B repeats
        k, b = cfg.num_variations, cfg.num_repeats
        usd_paths = []
        for i in range(k):
            usd_paths.extend([cfg.scene_usds[i % len(cfg.scene_usds)]] * b)

        cfg.scene.scene_asset.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths, random_choice=False,
        )
        cfg.scene.camera.width = cfg.camera_width
        cfg.scene.camera.height = cfg.camera_height

        super().__init__(cfg, render_mode, **kwargs)

        n, device = self.num_envs, self.device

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

        # Per-variation walkable grid (built lazily from walkable_cells.json)
        self._walkable_sets: dict[int, set[tuple[int, int]]] = {}
        # Per-variation adjacency: (ix, iy) → [east, north, west, south] (0/1)
        self._adjacency: dict[int, dict[tuple[int, int], list[int]]] = {}
        # Per-variation largest connected component (list of (ix, iy) cells)
        self._main_component: dict[int, list[tuple[int, int]]] = {}
        # Grid cell size in metres (loaded from walkable_cells.json, typically 0.5m)
        self._grid_step: float = 0.5

        # Lazy PhysX scene query interface
        self._physx_query = None

        # Precomputed yaw angle tensor
        self._yaw_angles = torch.tensor(_YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env reproducible RNGs (CPU generators — used for index sampling, not tensor ops)
        self._pose_gens = [
            torch.Generator(device="cpu").manual_seed(derive_seed(cfg.seed, "pose", i))
            for i in range(n)
        ]

    def create_vlm_env(self) -> CameraRelocVLMEnv:
        """Factory: return the Camera Relocalization VLM env."""
        return CameraRelocVLMEnv(self, CameraRelocVLMEnvCfg())

    # ── Scene setup ────────────────────────────────────────────────────────────

    def _setup_scene(self) -> None:
        super()._setup_scene()
        self._setup_lighting()

    # ── Step hooks ─────────────────────────────────────────────────────────────

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Apply navigation action: translation with walkability check, or rotation."""
        self.actions = actions.clone()
        act = actions[:, 0].long()  # (N,)

        self._submit_requested = act == _SUBMIT

        for i in range(self.num_envs):
            a = int(act[i].item())
            yaw = int(self._yaw_idx[i].item())

            if a in (_FORWARD, _BACKWARD, _STRAFE_LEFT, _STRAFE_RIGHT):
                # Compute unit grid displacement direction
                if a == _FORWARD:
                    dix, diy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
                elif a == _BACKWARD:
                    dix, diy = -_FORWARD_DX[yaw], -_FORWARD_DY[yaw]
                elif a == _STRAFE_LEFT:
                    dix, diy = _STRAFE_LEFT_DX[yaw], _STRAFE_LEFT_DY[yaw]
                else:  # STRAFE_RIGHT
                    dix, diy = _STRAFE_RIGHT_DX[yaw], _STRAFE_RIGHT_DY[yaw]

                cur_ix = int(self._pos_idx[i, 0].item())
                cur_iy = int(self._pos_idx[i, 1].item())
                var_id = int(self._variation_ids[i].item())
                var_adj = self._adjacency.get(var_id, {})

                # move_step=1.0m = 2 grid cells of 0.5m each.
                # Check both steps pass adjacency.
                # East=(1,0)=0, North=(0,1)=1, West=(-1,0)=2, South=(0,-1)=3
                dir_map = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
                d_idx = dir_map.get((dix, diy))
                if d_idx is not None:
                    # Step 1: cur → mid
                    mid_ix, mid_iy = cur_ix + dix, cur_iy + diy
                    adj1 = var_adj.get((cur_ix, cur_iy))
                    # Step 2: mid → dest
                    adj2 = var_adj.get((mid_ix, mid_iy))
                    if (adj1 is not None and adj1[d_idx]
                            and adj2 is not None and adj2[d_idx]):
                        self._pos_idx[i, 0] = mid_ix + dix
                        self._pos_idx[i, 1] = mid_iy + diy

            elif a in _TURN_DELTA:
                self._yaw_idx[i] = (yaw + _TURN_DELTA[a]) % 4

        self._write_camera_poses()

    def _apply_action(self) -> None:
        pass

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
        diff_cfg = _DIFFICULTY_RANGES[self.cfg.difficulty]
        min_steps, max_steps = diff_cfg[0], diff_cfg[1]

        # Per-env initial state storage
        init_pos_idx = torch.zeros(len(env_ids), 2, device=self.device, dtype=torch.long)
        init_yaw_idx = torch.zeros(len(env_ids), device=self.device, dtype=torch.long)

        for j, idx in enumerate(env_ids):
            var_id = int(self._variation_ids[idx].item())
            gen = self._pose_gens[idx]

            # Build walkable grid for this variation on first use
            if var_id not in self._walkable_sets:
                self._build_walkable_grid(var_id, idx)

            walkable = self._walkable_sets[var_id]
            adj = self._adjacency.get(var_id)

            # Use largest connected component for sampling
            comp = self._main_component.get(var_id, list(walkable))
            if not comp:
                comp = [(0, 0)]

            # Pre-filter to positions with enough open space (depth >= 2)
            _MIN_DEPTH = 2
            open_positions = [
                (ix, iy) for ix, iy in comp
                if max(self._open_depth(ix, iy, y, walkable) for y in range(4)) >= _MIN_DEPTH
            ]
            if not open_positions:
                open_positions = comp

            # With 2-cell moves (1m on 0.5m grid), agent can only reach cells
            # with the same (ix%2, iy%2) parity. Group positions by parity.
            _GRID_CELLS_PER_MOVE = round(self.cfg.move_step / self._grid_step)
            if _GRID_CELLS_PER_MOVE > 1:
                from collections import defaultdict as _ddict
                parity_groups: dict[tuple[int, int], list[tuple[int, int]]] = _ddict(list)
                for pos in open_positions:
                    parity_groups[(pos[0] % _GRID_CELLS_PER_MOVE,
                                   pos[1] % _GRID_CELLS_PER_MOVE)].append(pos)
                # Use the largest parity group
                open_positions = max(parity_groups.values(), key=len)

            # Random init + goal → BFS shortest path → check difficulty
            _MAX_RETRIES = 30
            bfs_dist = 0
            goal_ix, goal_iy, goal_yaw = 0, 0, 0
            init_ix, init_iy, init_yaw = 0, 0, 0
            for _retry in range(_MAX_RETRIES):
                # Randomly sample two positions from open positions (same parity)
                i1 = int(torch.randint(len(open_positions), (1,), generator=gen).item())
                i2 = int(torch.randint(len(open_positions), (1,), generator=gen).item())
                gix, giy = open_positions[i1]
                iix, iiy = open_positions[i2]
                if (gix, giy) == (iix, iiy):
                    continue  # same position, retry

                g_yaw = self._best_yaw(gix, giy, walkable, gen)
                i_yaw = self._best_yaw(iix, iiy, walkable, gen)

                # BFS shortest path from init to goal
                path_len = self._bfs_shortest_path_length(
                    iix, iiy, i_yaw, gix, giy, g_yaw, walkable, adj,
                )
                if path_len < 0:
                    continue  # unreachable (shouldn't happen in same component)

                if min_steps <= path_len <= max_steps:
                    goal_ix, goal_iy, goal_yaw = gix, giy, g_yaw
                    init_ix, init_iy, init_yaw = iix, iiy, i_yaw
                    bfs_dist = path_len
                    break
            else:
                # Retries exhausted — use last sampled pair regardless of difficulty
                goal_ix, goal_iy, goal_yaw = gix, giy, g_yaw
                init_ix, init_iy, init_yaw = iix, iiy, i_yaw
                bfs_dist = max(path_len, 0)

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

    def _setup_lighting(self) -> None:
        """Add dataset-specific lighting to the stage.

        InteriorAgent scenes have built-in lights, so no extra lights needed.
        InternScenes-Gen and SceneSmith scenes need manually added lights.
        """
        preset = self.cfg.lighting
        if preset == "interioragent":
            return  # scenes have their own lights

        from pxr import UsdLux, UsdGeom, Sdf, Gf
        stage = self.sim.stage

        if preset == "internscenes":
            # DomeLight: white, intensity=2.0, exposure=10.0
            dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/CameraReloc_DomeLight"))
            dome.CreateIntensityAttr(2.0)
            dome.CreateExposureAttr(10.0)
            dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
            dome.CreateDiffuseAttr(1.0)
            dome.CreateSpecularAttr(1.0)

            # DistantLight: intensity=2.5, exposure=11.0, angled for shadows
            dist = UsdLux.DistantLight.Define(
                stage, Sdf.Path("/World/CameraReloc_DistantLight"),
            )
            dist.CreateIntensityAttr(2.5)
            dist.CreateExposureAttr(11.0)
            dist.CreateAngleAttr(0.53)
            dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
            dist_prim = stage.GetPrimAtPath("/World/CameraReloc_DistantLight")
            xform = UsdGeom.Xformable(dist_prim)
            xform.AddRotateXYZOp()
            dist_prim.GetAttribute("xformOp:rotateXYZ").Set(
                Gf.Vec3f(25.0, 0.0, 160.0),
            )

        elif preset == "scenesmith":
            # DomeLight: light peach ambient
            dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/CameraReloc_DomeLight"))
            dome.CreateIntensityAttr(1.3)
            dome.CreateExposureAttr(9.5)
            dome.CreateColorAttr(Gf.Vec3f(1.0, 0.855, 0.725))
            dome.CreateDiffuseAttr(1.0)
            dome.CreateSpecularAttr(1.0)

            # SphereLight (point): white, at (4, 1, 6)
            light = UsdLux.SphereLight.Define(
                stage, Sdf.Path("/World/CameraReloc_PointLight"),
            )
            light.CreateIntensityAttr(100000.0)
            light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
            light.CreateTreatAsPointAttr(True)
            light.CreateRadiusAttr(0.02)
            light_prim = stage.GetPrimAtPath("/World/CameraReloc_PointLight")
            xform = UsdGeom.Xformable(light_prim)
            xform.AddTranslateOp()
            light_prim.GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(4.0, 1.0, 6.0),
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

        self.scene["camera"].set_world_poses_from_view(eye, lookat)

    def _build_walkable_grid(self, var_id: int, env_idx: int) -> None:
        """Pre-compute integer grid walkable positions for a variation.

        Strategy:
        0. Load pre-computed walkable_cells.json from the scene directory (fastest,
           most accurate — produced by scene_preprocessor/common/walkable_grid.py).
        1. Try downward PhysX raycasting (works when scene has collision geometry).
        2. If raycasting yields no hits (scene has only visual meshes), fall back to
           USD floor-mesh geometry: a cell is walkable iff its XY position lies within
           the 2-D bounding box of any floor mesh in the scene.

        Stores results in self._walkable_sets[var_id] as a set of (ix, iy) tuples.
        """
        ox = self.scene.env_origins[env_idx, 0].item()
        oy = self.scene.env_origins[env_idx, 1].item()
        step = self.cfg.move_step
        r = self.cfg.grid_search_radius
        n = int(round(r / step))  # search from -n to +n

        # ── Pass 0: walkable_cells.json (pre-computed, highest priority) ──────
        try:
            b_per_k = self.cfg.num_repeats
            scene_idx = var_id // b_per_k if b_per_k > 0 else var_id
            usd_path = self.cfg.scene_usds[scene_idx % len(self.cfg.scene_usds)]
            walkable_json = Path(usd_path).parent / "walkable_cells.json"
            if walkable_json.exists():
                from scene_preprocessor.common.walkable_grid import load_walkable_cells
                file_step, scene_cells, room_ids, adjacency, components = load_walkable_cells(walkable_json)
                if True:  # Accept any grid step from file
                    self._grid_step = file_step
                    # scene_cells are absolute scene indices; convert to env-origin-relative
                    ox_shift = round(ox / file_step)
                    oy_shift = round(oy / file_step)
                    walkable: set[tuple[int, int]] = {
                        (ix - ox_shift, iy - oy_shift) for ix, iy in scene_cells
                    }
                    # Shift adjacency keys
                    adj_shifted: dict[tuple[int, int], list[int]] = {
                        (ix - ox_shift, iy - oy_shift): adj
                        for (ix, iy), adj in adjacency.items()
                    }
                    # Build main component (largest connected component)
                    cells_list = [(ix - ox_shift, iy - oy_shift) for ix, iy in scene_cells]
                    if components:
                        main_comp = [cells_list[i] for i in components[0]]
                    else:
                        main_comp = cells_list

                    print(
                        f"[CameraReloc] Variation {var_id}: {len(walkable)} walkable, "
                        f"main component {len(main_comp)} cells, "
                        f"{len(adj_shifted)} adjacency entries "
                        f"(walkable_cells.json, step={file_step}m)"
                    )
                    self._walkable_sets[var_id] = walkable
                    self._adjacency[var_id] = adj_shifted
                    self._main_component[var_id] = main_comp
                    return
        except Exception as exc:  # noqa: BLE001
            print(f"[CameraReloc] walkable_cells.json load failed: {exc}")

        # ── Pass 1: physics raycasting ─────────────────────────────────────────
        walkable: set[tuple[int, int]] = set()
        any_hit = False
        for ix in range(-n, n + 1):
            for iy in range(-n, n + 1):
                wx = ox + ix * step
                wy = oy + iy * step
                result = self._raycast_hit_z(wx, wy)
                if result is not None:
                    any_hit = True
                    if result <= self.cfg.floor_hit_max_z:
                        walkable.add((ix, iy))

        if any_hit:
            total = (2 * n + 1) ** 2
            print(
                f"[CameraReloc] Variation {var_id}: {len(walkable)}/{total} walkable "
                f"(raycast, radius={r}m, step={step}m)"
            )
            self._walkable_sets[var_id] = walkable
            return

        # ── Pass 2: USD floor-mesh bounding boxes (fallback for visual-only scenes) ─
        floor_boxes = self._get_floor_mesh_boxes(env_idx)
        if floor_boxes:
            for ix in range(-n, n + 1):
                for iy in range(-n, n + 1):
                    wx = ox + ix * step
                    wy = oy + iy * step
                    for (xmin, ymin, xmax, ymax) in floor_boxes:
                        if xmin <= wx <= xmax and ymin <= wy <= ymax:
                            walkable.add((ix, iy))
                            break
            msg = (
                f"[CameraReloc] Variation {var_id}: {len(walkable)} walkable "
                f"(USD floor bounds, {len(floor_boxes)} floor meshes, "
                f"bounds xmin={min(b[0] for b in floor_boxes):.1f} xmax={max(b[2] for b in floor_boxes):.1f} "
                f"ymin={min(b[1] for b in floor_boxes):.1f} ymax={max(b[3] for b in floor_boxes):.1f})"
            )
            print(msg)
        else:
            # No collision and no floor meshes found — accept all grid cells
            for ix in range(-n, n + 1):
                for iy in range(-n, n + 1):
                    walkable.add((ix, iy))
            print(
                f"[CameraReloc] Variation {var_id}: {len(walkable)} walkable "
                f"(no floor geometry found — all cells accepted)"
            )

        self._walkable_sets[var_id] = walkable

    def _raycast_hit_z(self, world_x: float, world_y: float) -> float | None:
        """Downward raycast from nav_height; return hit Z or None if no hit / error."""
        try:
            if self._physx_query is None:
                from omni.physx import get_physx_scene_query_interface
                self._physx_query = get_physx_scene_query_interface()
            import carb
            origin = carb.Float3(world_x, world_y, self.cfg.nav_height)
            hit = self._physx_query.raycast_closest(
                origin, carb.Float3(0.0, 0.0, -1.0), self.cfg.nav_height + 1.0
            )
            if not hit or not hit.get("hit", False):
                return None
            return float(hit["position"][2])
        except Exception:  # noqa: BLE001
            return None

    def _get_floor_mesh_boxes(self, env_idx: int) -> list[tuple[float, float, float, float]]:
        """Return list of (xmin, ymin, xmax, ymax) bounding boxes for walkable regions.

        Priority:
        1. rooms.json next to the scene USD → room polygon bounding boxes (reliable)
        2. USD BBoxCache on floor meshes (fallback; may be inaccurate for some scenes)

        Offsets all coordinates by env_origin so results are in world (Isaac Lab) frame.
        """
        ox = self.scene.env_origins[env_idx, 0].item()
        oy = self.scene.env_origins[env_idx, 1].item()

        # ── 1. rooms.json ────────────────────────────────────────────────────
        try:
            var_id_for_usd = int(self._variation_ids[env_idx].item())
            b_per_k = self.cfg.num_repeats
            scene_idx = var_id_for_usd // b_per_k if b_per_k > 0 else var_id_for_usd
            usd_path = self.cfg.scene_usds[scene_idx % len(self.cfg.scene_usds)]
            rooms_json = Path(usd_path).parent / "rooms.json"
            if rooms_json.exists():
                import json
                with open(rooms_json) as f:
                    rooms = json.load(f)
                boxes: list[tuple[float, float, float, float]] = []
                for room in rooms:
                    pts = room.get("polygon", [])
                    if not pts:
                        continue
                    xs = [p[0] + ox for p in pts]
                    ys = [p[1] + oy for p in pts]
                    boxes.append((min(xs), min(ys), max(xs), max(ys)))
                if boxes:
                    return boxes
        except Exception as exc:  # noqa: BLE001
            print(f"[CameraReloc] rooms.json load error: {exc}")

        # ── 2. USD BBoxCache fallback ─────────────────────────────────────────
        try:
            import omni.usd
            from pxr import UsdGeom, Usd
            stage = omni.usd.get_context().get_stage()
            env_root = f"/World/envs/env_{env_idx}"
            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
            )
            boxes = []
            for prim in stage.Traverse():
                path_str = str(prim.GetPath())
                if path_str.startswith(env_root) and "floor" in path_str.lower():
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    try:
                        bound = bbox_cache.ComputeWorldBound(prim)
                        rng = bound.GetRange()
                        if rng.IsEmpty():
                            continue
                        mi, ma = rng.GetMin(), rng.GetMax()
                        # Sanity check: skip very large bboxes (likely coord system mismatch)
                        if (ma[0] - mi[0]) > 100 or (ma[1] - mi[1]) > 100:
                            continue
                        boxes.append((float(mi[0]), float(mi[1]), float(ma[0]), float(ma[1])))
                    except Exception:  # noqa: BLE001
                        continue
            return boxes
        except Exception as exc:  # noqa: BLE001
            print(f"[CameraReloc] floor mesh scan error: {exc}")
            return []

    @staticmethod
    def _open_depth(ix: int, iy: int, yaw: int, walkable: set[tuple[int, int]]) -> int:
        """Count consecutive walkable cells in the forward direction from (ix, iy)."""
        dx, dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        depth = 0
        cx, cy = ix + dx, iy + dy
        while (cx, cy) in walkable:
            depth += 1
            cx += dx
            cy += dy
        return depth

    @staticmethod
    def _bfs_shortest_path_length(
        init_ix: int, init_iy: int, init_yaw: int,
        goal_ix: int, goal_iy: int, goal_yaw: int,
        walkable: set[tuple[int, int]],
        adjacency: dict[tuple[int, int], list[int]] | None = None,
    ) -> int:
        """BFS shortest path from init to goal. Returns path length or -1 if unreachable."""
        _DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

        start = (init_ix, init_iy, init_yaw)
        goal = (goal_ix, goal_iy, goal_yaw)
        if start == goal:
            return 0

        visited: set[tuple[int, int, int]] = {start}
        queue: deque[tuple[int, int, int, int]] = deque([(init_ix, init_iy, init_yaw, 0)])

        while queue:
            ix, iy, yaw, d = queue.popleft()

            neighbors: list[tuple[int, int, int]] = []

            # Translations (2 grid cells per action)
            for a_dx, a_dy in (
                (_FORWARD_DX[yaw], _FORWARD_DY[yaw]),
                (-_FORWARD_DX[yaw], -_FORWARD_DY[yaw]),
                (_STRAFE_LEFT_DX[yaw], _STRAFE_LEFT_DY[yaw]),
                (_STRAFE_RIGHT_DX[yaw], _STRAFE_RIGHT_DY[yaw]),
            ):
                mid_ix, mid_iy = ix + a_dx, iy + a_dy
                nix, niy = ix + 2 * a_dx, iy + 2 * a_dy
                if adjacency is not None:
                    d_idx = _DIR_MAP.get((a_dx, a_dy))
                    adj1 = adjacency.get((ix, iy))
                    adj2 = adjacency.get((mid_ix, mid_iy))
                    if (d_idx is not None
                            and adj1 is not None and adj1[d_idx]
                            and adj2 is not None and adj2[d_idx]):
                        neighbors.append((nix, niy, yaw))
                else:
                    if (mid_ix, mid_iy) in walkable and (nix, niy) in walkable:
                        neighbors.append((nix, niy, yaw))

            # Rotations
            for delta in (1, -1, 2):
                neighbors.append((ix, iy, (yaw + delta) % 4))

            for state in neighbors:
                if state == goal:
                    return d + 1
                if state not in visited:
                    visited.add(state)
                    queue.append((*state, d + 1))

        return -1  # unreachable

    @staticmethod
    def _best_yaw(
        ix: int, iy: int, walkable: set[tuple[int, int]], gen: torch.Generator,
    ) -> int:
        """Pick the yaw direction with the deepest open space ahead."""
        depths = [CameraRelocEnv._open_depth(ix, iy, y, walkable) for y in range(4)]
        max_d = max(depths)
        if max_d == 0:
            # Completely enclosed — pick random
            return int(torch.randint(4, (1,), generator=gen).item())
        best = [y for y in range(4) if depths[y] == max_d]
        return best[int(torch.randint(len(best), (1,), generator=gen).item())]

    @staticmethod
    def _bfs_reachable(
        walkable: set[tuple[int, int]],
        goal_ix: int,
        goal_iy: int,
        goal_yaw: int,
        max_depth: int,
        adjacency: dict[tuple[int, int], list[int]] | None = None,
    ) -> dict[int, list[tuple[int, int, int]]]:
        """BFS from goal state to find all (ix, iy, yaw_idx) states by step count.

        Args:
            walkable: Set of valid (ix, iy) positions.
            goal_ix, goal_iy: Goal grid position.
            goal_yaw: Goal yaw index [0–3].
            max_depth: Maximum BFS depth (= max episode steps for difficulty cap).
            adjacency: Per-cell directional connectivity [E, N, W, S].
                If None, falls back to walkable-set membership check.

        Returns:
            Dict mapping BFS depth → list of (ix, iy, yaw_idx) states.
        """
        # Direction index: East=0, North=1, West=2, South=3
        _DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

        start = (goal_ix, goal_iy, goal_yaw)
        visited: dict[tuple[int, int, int], int] = {start: 0}
        queue: deque[tuple[int, int, int, int]] = deque([(goal_ix, goal_iy, goal_yaw, 0)])
        by_depth: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        by_depth[0].append(start)

        while queue:
            ix, iy, yaw, d = queue.popleft()
            if d >= max_depth:
                continue

            neighbors: list[tuple[int, int, int]] = []

            # Translations: each action moves 2 grid cells (1.0m = 2×0.5m).
            # Check adjacency for both steps: cur→mid and mid→dest.
            for a_dx, a_dy in (
                (_FORWARD_DX[yaw], _FORWARD_DY[yaw]),
                (-_FORWARD_DX[yaw], -_FORWARD_DY[yaw]),
                (_STRAFE_LEFT_DX[yaw], _STRAFE_LEFT_DY[yaw]),
                (_STRAFE_RIGHT_DX[yaw], _STRAFE_RIGHT_DY[yaw]),
            ):
                mid_ix, mid_iy = ix + a_dx, iy + a_dy
                nix, niy = ix + 2 * a_dx, iy + 2 * a_dy
                if adjacency is not None:
                    d_idx = _DIR_MAP.get((a_dx, a_dy))
                    adj1 = adjacency.get((ix, iy))
                    adj2 = adjacency.get((mid_ix, mid_iy))
                    if (d_idx is not None
                            and adj1 is not None and adj1[d_idx]
                            and adj2 is not None and adj2[d_idx]):
                        neighbors.append((nix, niy, yaw))
                else:
                    if (mid_ix, mid_iy) in walkable and (nix, niy) in walkable:
                        neighbors.append((nix, niy, yaw))

            # Rotations: stay at same position
            for delta in (1, -1, 2):
                neighbors.append((ix, iy, (yaw + delta) % 4))

            for state in neighbors:
                if state not in visited:
                    visited[state] = d + 1
                    by_depth[d + 1].append(state)
                    queue.append((*state, d + 1))

        return dict(by_depth)

    # ── Accessors for test/debug ───────────────────────────────────────────────

    def pos_local(self, env_idx: int) -> tuple[float, float]:
        """Return current (local_x, local_y) for an env."""
        ix = int(self._pos_idx[env_idx, 0].item())
        iy = int(self._pos_idx[env_idx, 1].item())
        return ix * self._grid_step, iy * self._grid_step

    def goal_pos_local(self, env_idx: int) -> tuple[float, float]:
        """Return goal (local_x, local_y) for an env."""
        gx = int(self._goal_pos_idx[env_idx, 0].item())
        gy = int(self._goal_pos_idx[env_idx, 1].item())
        return gx * self._grid_step, gy * self._grid_step

    def yaw_deg(self, env_idx: int) -> float:
        """Return current yaw in degrees."""
        return math.degrees(_YAW_ANGLES[int(self._yaw_idx[env_idx].item())])

    def goal_yaw_deg(self, env_idx: int) -> float:
        """Return goal yaw in degrees."""
        return math.degrees(_YAW_ANGLES[int(self._goal_yaw_idx[env_idx].item())])


# ── VLM Env ────────────────────────────────────────────────────────────────────


class CameraRelocVLMEnv(BaseVLMEnv):
    """VLM env for Camera Relocalization — parses navigation text commands."""

    cfg: CameraRelocVLMEnvCfg

    _ACTION_RE = re.compile(
        r'\b(move_forward|move_backward|strafe_left|strafe_right'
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
                f"GOAL viewpoint: {IMAGE_PLACEHOLDER} "
                f"Your CURRENT viewpoint: {IMAGE_PLACEHOLDER} "
                "Navigate to match the goal."
            )
        return f"Step {step}: your current viewpoint is {IMAGE_PLACEHOLDER}"

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random non-submit, non-noop action."""
        return random.choice([
            "move_forward", "move_backward",
            "strafe_left", "strafe_right",
            "turn_left", "turn_right", "turnaround",
        ])
