"""SpatialRelation task — grid-based constraint satisfaction Env and VLM Env.

Agent places target objects on grid cells to satisfy spatial relation
constraints expressed in natural language.  Background objects serve as
fixed reference points.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.utils.usd import ensure_rigid_body_api
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .constants import (
    ACT_IDX,
    ACTION_RE,
    CAMERA_EYE,
    CAMERA_TARGET,
    CELL_SIZE,
    DIFFICULTY_CONFIGS,
    N_MAX_BGS,
    N_MAX_TARGETS,
    TABLE_HEIGHT,
    cell_name,
    cell_to_world,
    name_to_cell,
    staging_area_y,
)
from .relation_utils import (
    DIFFICULTY_TYPES,
    Constraint,
    check_constraint,
    extract_constraints,
)
from .spatial_relation_env_cfg import (
    SpatialRelationEnvCfg,
    SpatialRelationVLMEnvCfg,
)
from .spatial_relation_metrics import SpatialRelationMetrics
from .utils import match_target, read_bg_from_meta

# Position used to hide unused target slots (well below the ground plane)
_HIDDEN_POS = (0.0, 0.0, -10.0)


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------


class SpatialRelationEnv(BaseSpatialEnv):
    """Grid-based Spatial Relation environment.

    Action tensor ``(N, 3)``: ``[action_type, target_idx, cell_encoded]``.
    ``cell_encoded = col * grid_size + row`` (0-based).
    """

    cfg: SpatialRelationEnvCfg

    def __init__(
        self,
        cfg: SpatialRelationEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ) -> None:
        if cfg.difficulty in DIFFICULTY_CONFIGS:
            cfg.max_episode_steps = DIFFICULTY_CONFIGS[cfg.difficulty].max_episode_steps

        # ---- asset setup from manifest (required) ----
        assert cfg.manifest, "SpatialRelationEnv requires a manifest."
        self._entries_per_env, usd_paths = select_and_flatten_assets(
            cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            filter_fn=lambda e: e.meta.get("difficulty") == cfg.difficulty,
        )
        cfg.scene.target_objects.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths["target"], random_choice=False,
        )
        cfg.scene.background_objects.spawn = sim_utils.MultiUsdFileCfg(
            usd_path=usd_paths["background"], random_choice=False,
        )

        super().__init__(cfg, render_mode, **kwargs)

        # ---- camera ----
        eye = self.scene.env_origins + torch.tensor(CAMERA_EYE, device=self.device)
        target = self.scene.env_origins + torch.tensor(CAMERA_TARGET, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

        n = self.num_envs
        gs = cfg.grid_size

        # ---- cache RigidObject handles for target slots ----
        self._targets = [self.scene[f"target_{i}"] for i in range(N_MAX_TARGETS)]

        # ---- tensor state buffers ----
        self._target_positions = torch.zeros(n, N_MAX_TARGETS, 3, device=self.device)
        self._target_placed = torch.zeros(n, N_MAX_TARGETS, device=self.device, dtype=torch.bool)
        self._bg_positions = torch.zeros(n, N_MAX_BGS, 3, device=self.device)
        self._num_targets = torch.zeros(n, device=self.device, dtype=torch.long)
        self._num_bgs = torch.zeros(n, device=self.device, dtype=torch.long)

        # ---- per-env non-tensor state ----
        self._constraints: list[list[Constraint]] = [[] for _ in range(n)]
        self._descriptions: list[list[str]] = [[] for _ in range(n)]
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._feedback: list[str] = [""] * n

        # ---- derived geometry ----
        self._staging_y = staging_area_y(gs)

        # ---- per-env RNGs ----
        self._task_rngs = [
            random.Random(derive_seed(cfg.seed, "task", self._variation_ids[i].item()))
            for i in range(n)
        ]

    # ------------------------------------------------------------------
    # Factory & info
    # ------------------------------------------------------------------

    def create_vlm_env(self) -> SpatialRelationVLMEnv:
        return SpatialRelationVLMEnv(self, SpatialRelationVLMEnvCfg())

    def create_metrics(self) -> SpatialRelationMetrics:
        return SpatialRelationMetrics()

    def episode_info(self) -> dict:
        return {
            "constraint_texts": [
                [c.description for c in self._constraints[i]]
                for i in range(self.num_envs)
            ],
            "num_constraints": [
                len(self._constraints[i]) for i in range(self.num_envs)
            ],
        }

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def _setup_scene(self) -> None:
        """Apply RigidBodyAPI to target children before sim.reset()."""
        super()._setup_scene()
        for i in range(N_MAX_TARGETS):
            ensure_rigid_body_api(
                self.cfg.scene.__dict__[f"target_{i}"].prim_path,
            )

    # ------------------------------------------------------------------
    # Pose helpers
    # ------------------------------------------------------------------

    def _write_target_pose(self, tidx: int, env_ids: torch.Tensor) -> None:
        """Write buffered positions of target *tidx* to sim for given envs."""
        target = self._targets[tidx]
        n = env_ids.shape[0]
        pose = torch.zeros(n, 7, device=self.device)
        pose[:, :3] = self._target_positions[env_ids, tidx] + self.scene.env_origins[env_ids]
        pose[:, 3] = 1.0  # identity quaternion w
        vel = torch.zeros(n, 6, device=self.device)
        target.write_root_pose_to_sim(pose, env_ids=env_ids)
        target.write_root_velocity_to_sim(vel, env_ids=env_ids)
        target.reset(env_ids=env_ids)

    # ------------------------------------------------------------------
    # Step hooks
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process ``place`` / ``done`` actions.

        Actions tensor ``(N, 3)``: ``[action_index, target_idx, cell_encoded]``.
        Action 0 = noop (no-op): branches on ``ACT_IDX["place"]`` / ``ACT_IDX["done"]``
        skip the noop rows naturally.
        """
        self.actions = actions.clone()
        action_type = actions[:, 0].long()
        target_idx = actions[:, 1].long()
        cell_encoded = actions[:, 2].long()

        gs = self.cfg.grid_size
        # Accumulate: once an env requests `done`, the flag stays set until reset.
        self._done_requested = self._done_requested | (action_type == ACT_IDX["done"])
        self._feedback = [""] * self.num_envs

        # ---- process place actions ----
        (placing_envs,) = (action_type == ACT_IDX["place"]).nonzero(as_tuple=True)
        placed_by_tidx: dict[int, list[int]] = {}

        for eid in placing_envs.tolist():
            tidx = target_idx[eid].item()
            col = cell_encoded[eid].item() // gs
            row = cell_encoded[eid].item() % gs
            nt = self._num_targets[eid].item()

            if tidx < 0 or tidx >= nt:
                self._feedback[eid] = "Invalid target."
                continue
            if self._target_placed[eid, tidx]:
                self._feedback[eid] = (
                    f"{self._descriptions[eid][tidx]} is already placed."
                )
                continue

            wx, wy = cell_to_world(col, row, gs)
            self._target_positions[eid, tidx] = torch.tensor(
                [wx, wy, TABLE_HEIGHT], device=self.device,
            )
            self._target_placed[eid, tidx] = True

            placed_by_tidx.setdefault(tidx, []).append(eid)
            self._feedback[eid] = (
                f"Placed {self._descriptions[eid][tidx]} at {cell_name(col, row)}."
            )

        # Batch-write poses per target slot
        for tidx, eids in placed_by_tidx.items():
            self._write_target_pose(tidx, torch.tensor(eids, device=self.device))

        if placed_by_tidx:
            self._render_warmup()

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length

        statuses = self._get_constraint_status()
        success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        for i in range(self.num_envs):
            if terminated[i] and self._constraints[i]:
                success[i] = all(statuses[i])

        self._step_info["success"] = success
        self._step_info["constraint_satisfaction"] = statuses
        return terminated, truncated

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        allowed_types = DIFFICULTY_TYPES[self.cfg.difficulty]
        diff_cfg = DIFFICULTY_CONFIGS[self.cfg.difficulty]
        gs = self.cfg.grid_size
        ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        for eid in env_ids:
            rng = self._task_rngs[eid]
            entry = self._entries_per_env[eid]

            # ---- read descriptions from manifest meta ----
            targets_meta = entry.meta["target_objects"]
            nt = len(targets_meta)
            self._num_targets[eid] = nt

            bg_pos, bg_desc = read_bg_from_meta(entry, self.device, TABLE_HEIGHT)
            nb = bg_pos.shape[0]
            self._num_bgs[eid] = nb

            self._descriptions[eid] = (
                [t["description"] for t in targets_meta] + bg_desc
            )

            # ---- write background positions ----
            self._bg_positions[eid] = 0.0
            if nb > 0:
                self._bg_positions[eid, :nb] = bg_pos

            # ---- generate random goal cells for targets ----
            all_cells = [(c, r) for c in range(gs) for r in range(gs)]
            rng.shuffle(all_cells)
            goal_cells = all_cells[:nt]

            goal_positions = torch.tensor(
                [[*cell_to_world(c, r, gs), TABLE_HEIGHT] for c, r in goal_cells],
                device=self.device,
            )

            # ---- extract constraints from the ideal layout ----
            all_pos = (
                torch.cat([goal_positions, bg_pos]) if nb > 0 else goal_positions
            )
            self._constraints[eid] = extract_constraints(
                all_pos, list(range(nt)), self._descriptions[eid],
                allowed_types, rng.randint(*diff_cfg.num_constraints),
                rng, cell_size=CELL_SIZE,
            )

            # ---- place targets in the staging area; hide unused slots ----
            self._target_placed[eid] = False
            for t in range(nt):
                x_offset = (t - (nt - 1) / 2) * CELL_SIZE * 2.0
                self._target_positions[eid, t] = torch.tensor(
                    [x_offset, self._staging_y, TABLE_HEIGHT], device=self.device,
                )
            if nt < N_MAX_TARGETS:
                self._target_positions[eid, nt:] = torch.tensor(
                    _HIDDEN_POS, device=self.device,
                )

            self._feedback[eid] = ""

        # ---- batch-write all target poses to sim ----
        for tidx in range(N_MAX_TARGETS):
            self._write_target_pose(tidx, ids_t)

        self._done_requested[ids_t] = False
        self._sync_and_render()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _all_positions(self, env_idx: int) -> torch.Tensor:
        """Active target + background positions for one env -> ``(T+B, 3)``."""
        nt = self._num_targets[env_idx].item()
        nb = self._num_bgs[env_idx].item()
        parts = [self._target_positions[env_idx, :nt]]
        if nb > 0:
            parts.append(self._bg_positions[env_idx, :nb])
        return torch.cat(parts)

    def _get_constraint_status(self) -> list[list[bool]]:
        """Per-constraint satisfaction status for all envs."""
        return [
            [check_constraint(c, self._all_positions(i))
             for c in self._constraints[i]]
            for i in range(self.num_envs)
        ]


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class SpatialRelationVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Spatial Relation — parses ``place(desc, cell)`` / ``done``."""

    cfg: SpatialRelationVLMEnvCfg
    env: SpatialRelationEnv

    def get_system_prompt(self) -> str:
        gs = self.env.cfg.grid_size
        return self.cfg.system_prompt_template.format(
            grid_size=gs,
            max_col=chr(ord("A") + gs - 1),
        )

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``place(desc, cell)`` or ``done``; ``extras = [target_idx, cell_encoded]``."""
        match = ACTION_RE.search(text.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        if name == "done":
            return {"action": "done", "extras": [0.0, 0.0]}
        if name == "place":
            desc, cell_str = match.group(2), match.group(3)
            if not desc or not cell_str:
                return {"action": None}
            gs = self.env.cfg.grid_size
            tidx = match_target(desc.strip(), self._target_descs(env_idx))
            cell = name_to_cell(cell_str.strip(), gs)
            if tidx < 0 or cell is None:
                return {"action": None}
            col, row_val = cell
            return {"action": "place", "extras": [float(tidx), float(col * gs + row_val)]}
        return {"action": None}

    def _target_descs(self, env_idx: int) -> list[str]:
        """Target-only descriptions for one env."""
        nt = self.env._num_targets[env_idx].item()
        return self.env._descriptions[env_idx][:nt]

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Step 0: image + targets + constraints.  Step N: image + feedback + status."""
        step = self.env.episode_length_buf[env_idx].item()
        constraints = self.env._constraints[env_idx]
        gs = self.env.cfg.grid_size
        max_col = chr(ord("A") + gs - 1)

        if step == 0:
            target_lines = "\n".join(
                f"  - {d}" for d in self._target_descs(env_idx)
            )
            constraint_lines = "\n".join(
                f"  {i + 1}. {c.description}" for i, c in enumerate(constraints)
            )
            return (
                f"{IMAGE_PLACEHOLDER}\n"
                f"Grid: {gs}x{gs} (columns A-{max_col}, rows 1-{gs}). "
                f"North is up.\n"
                f"Target objects to place:\n{target_lines}\n"
                f"Constraints to satisfy:\n{constraint_lines}\n"
                f"Place each target on a grid cell to satisfy ALL constraints."
            )

        # Subsequent steps
        feedback = self.env._feedback[env_idx]
        statuses = info.get("constraint_satisfaction", [])
        env_status = statuses[env_idx] if env_idx < len(statuses) else []
        status_lines = []
        for i, c in enumerate(constraints):
            sat = env_status[i] if i < len(env_status) else False
            mark = "OK" if sat else "NOT satisfied"
            status_lines.append(f"  {i + 1}. [{mark}] {c.description}")

        sat_count = sum(1 for s in env_status if s)
        parts = [IMAGE_PLACEHOLDER]
        if feedback:
            parts.append(feedback)
        parts.append(
            f"Step {step} - {sat_count}/{len(constraints)} constraints satisfied:"
        )
        parts.extend(status_lines)
        return "\n".join(parts)

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random ``place`` or ``done`` action for debugging."""
        env = self.env
        nt = env._num_targets[env_idx].item()
        gs = env.cfg.grid_size
        unplaced = [
            t for t in range(nt) if not env._target_placed[env_idx, t]
        ]
        if not unplaced:
            return "done"
        tidx = self._rng.choice(unplaced)
        desc = env._descriptions[env_idx][tidx]
        col, row = self._rng.randint(0, gs - 1), self._rng.randint(0, gs - 1)
        return f"place({desc}, {cell_name(col, row)})"

