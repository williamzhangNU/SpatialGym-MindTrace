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
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils import (
    make_per_env_python_rngs,
    set_camera_view_from_env,
    write_pose,
)
from spatial_gym.core.utils.answer_tag import extract_answer_tag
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
    PlacementState,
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
        set_camera_view_from_env(
            self.scene["camera"], self.scene.env_origins,
            eye_local=CAMERA_EYE, target_local=CAMERA_TARGET,
        )

        n = self.num_envs
        gs = cfg.grid_size

        # ---- cache RigidObject handles for target slots ----
        self._targets = [self.scene[f"target_{i}"] for i in range(N_MAX_TARGETS)]

        # STATE: per-env target placements.
        self._target_positions = torch.zeros(n, N_MAX_TARGETS, 3, device=self.device)
        self._target_placed = torch.zeros(n, N_MAX_TARGETS, device=self.device, dtype=torch.bool)
        # Episode constants set in _reset_idx (background layout + per-env target/bg counts).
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
        self._task_rngs = make_per_env_python_rngs(self, "task")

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
        # ``kinematic_enabled=False`` avoids an Isaac Sim 5.0 GPU tensor-view bug:
        # kinematic prims under ``MultiUsdFileCfg`` cause CUDA illegal memory
        # access in ``GpuRigidBodyView`` at the first physics step. Disable
        # gravity to keep targets stationary without using kinematic mode.
        _props = RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True)
        for i in range(N_MAX_TARGETS):
            ensure_rigid_body_api(
                self.cfg.scene.__dict__[f"target_{i}"].prim_path,
                _props,
            )

    # ------------------------------------------------------------------
    # Pose helpers
    # ------------------------------------------------------------------

    def _write_target_pose(self, tidx: int, env_ids: torch.Tensor) -> None:
        """Write buffered positions of target *tidx* to sim for given envs."""
        write_pose(
            self._targets[tidx], self.scene.env_origins, env_ids,
            pos_local=self._target_positions[env_ids, tidx],
        )

    # ------------------------------------------------------------------
    # Step hooks
    # ------------------------------------------------------------------

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Process ``place`` / ``done``; actions ``(N, 3) = [act, tidx, cell]``.

        Batched scatter writes valid placements; per-env ``_feedback`` strings
        stay on the env buffer and are filled in a small loop over placers.
        """
        action_type = actions[:, 0].long()
        target_idx = actions[:, 1].long()
        cell_encoded = actions[:, 2].long()

        gs = self.cfg.grid_size
        self._done_requested = self._done_requested | (action_type == ACT_IDX["done"])
        self._feedback = [""] * self.num_envs

        is_place = action_type == ACT_IDX["place"]
        # ``target_idx`` may be OOB for failed actions; clamp to a safe gather index.
        safe_tidx = target_idx.clamp(0, N_MAX_TARGETS - 1)
        in_range = (target_idx >= 0) & (target_idx < self._num_targets)
        already_placed = self._target_placed.gather(
            1, safe_tidx.unsqueeze(1),
        ).squeeze(1)
        can_place = is_place & in_range & ~already_placed
        action_failed = is_place & ~(in_range & ~already_placed)

        col = cell_encoded // gs
        row = cell_encoded % gs
        half = gs * CELL_SIZE / 2.0
        wx = -half + (col.float() + 0.5) * CELL_SIZE
        wy = -half + (row.float() + 0.5) * CELL_SIZE
        mask_ids = can_place.nonzero(as_tuple=True)[0]
        chosen_tidx = safe_tidx[mask_ids]
        new_pos = torch.stack(
            [wx[mask_ids], wy[mask_ids],
             torch.full_like(wx[mask_ids], TABLE_HEIGHT)], dim=-1,
        )
        self._target_positions[mask_ids, chosen_tidx] = new_pos
        self._target_placed[mask_ids, chosen_tidx] = True

        for eid in is_place.nonzero(as_tuple=True)[0].tolist():
            tidx = int(target_idx[eid].item())
            if not bool(in_range[eid].item()):
                self._feedback[eid] = "Invalid target."
            elif bool(already_placed[eid].item()):
                self._feedback[eid] = (
                    f"{self._descriptions[eid][tidx]} is already placed."
                )
            else:
                c = int(col[eid].item())
                r = int(row[eid].item())
                self._feedback[eid] = (
                    f"Placed {self._descriptions[eid][tidx]} at {cell_name(c, r)}."
                )

        return {"action_failed": action_failed}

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

        self.commit_states(ids_t)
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

    # ------------------------------------------------------------------
    # State I/O
    # ------------------------------------------------------------------

    def get_states(
        self, env_ids: Sequence[int] | None = None,
    ) -> list[PlacementState]:
        """Read placements; decodes world coords → ``(col, row)`` then delegates to :meth:`PlacementState.from_tensors`."""
        gs = self.cfg.grid_size
        half = gs * CELL_SIZE / 2.0
        col = ((self._target_positions[..., 0] + half) / CELL_SIZE - 0.5).round().long()
        row = ((self._target_positions[..., 1] + half) / CELL_SIZE - 0.5).round().long()
        cells_xy = torch.stack([col, row], dim=-1)
        return PlacementState.from_tensors(
            {"cells_xy": cells_xy, "placed": self._target_placed,
             "num_targets": self._num_targets},
            self._to_env_ids(env_ids),
        )

    def set_states(
        self,
        states: Sequence[PlacementState],
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write placements (no sim flush). Monotonic: ``cell=None`` requires the slot to already be unplaced."""
        ids = self._to_env_ids(env_ids).tolist()
        packed = PlacementState.to_tensors(states, self.device)
        gs = self.cfg.grid_size
        half = gs * CELL_SIZE / 2.0
        wx = -half + (packed["cells_xy"][..., 0].float() + 0.5) * CELL_SIZE
        wy = -half + (packed["cells_xy"][..., 1].float() + 0.5) * CELL_SIZE
        for k, i in enumerate(ids):
            nt = int(self._num_targets[i].item())
            n_state = int(packed["num_targets"][k].item())
            assert n_state == nt, (
                f"PlacementState[{i}] has {n_state} cells, env has {nt}."
            )
            for t in range(nt):
                if bool(packed["placed"][k, t].item()):
                    self._target_positions[i, t, 0] = wx[k, t]
                    self._target_positions[i, t, 1] = wy[k, t]
                    self._target_positions[i, t, 2] = TABLE_HEIGHT
                    self._target_placed[i, t] = True
                else:
                    assert not bool(self._target_placed[i, t].item()), (
                        f"set_states cannot unplace env={i} target={t}."
                    )

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Push the buffered target placements to sim (per-slot batched)."""
        ids = self._to_env_ids(env_ids)
        for tidx in range(N_MAX_TARGETS):
            self._write_target_pose(tidx, ids)


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class SpatialRelationVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Spatial Relation — parses ``place(desc, cell)`` / ``done``."""

    cfg: SpatialRelationVLMEnvCfg
    env: SpatialRelationEnv

    def get_system_prompt(self) -> str:
        gs = self.env.cfg.grid_size
        return super().get_system_prompt().format(
            grid_size=gs,
            max_col=chr(ord("A") + gs - 1),
        )

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``place(desc, cell)`` or ``done``; ``extras = [target_idx, cell_encoded]``.

        Prefers the content of ``<answer>...</answer>``; falls back to scanning
        the full reply so models that omit the tag still work.
        """
        scope = extract_answer_tag(text) or text
        match = ACTION_RE.search(scope.strip())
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

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Remind the agent of the valid grammar; include the current top-down view."""
        gs = self.env.cfg.grid_size
        max_col = chr(ord("A") + gs - 1)
        return (
            f"Unparseable. Use place(<target>, <cell>) or done. "
            f"Cells are A1..{max_col}{gs}. {IMAGE_PLACEHOLDER}"
        )

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        """Random ``place(desc, cell)``; no ``done``, duplicates harmless."""
        env = self.env
        nt = env._num_targets[env_idx].item()
        gs = env.cfg.grid_size
        tidx = rng.randint(0, nt - 1)
        desc = env._descriptions[env_idx][tidx]
        col, row = rng.randint(0, gs - 1), rng.randint(0, gs - 1)
        return f"place({desc}, {cell_name(col, row)})"

