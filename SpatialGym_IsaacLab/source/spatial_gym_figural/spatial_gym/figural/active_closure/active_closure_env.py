"""ActiveClosure task — Env and VLM Env (multi-turn voxel object identification)."""

from __future__ import annotations

import random
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from pxr import UsdGeom

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils import make_per_env_torch_generators, set_camera_view_from_env
from spatial_gym.core.utils.answer_tag import extract_answer_tag
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .active_closure_env_cfg import ActiveClosureEnvCfg, ActiveClosureVLMEnvCfg
from .active_closure_metrics import ActiveClosureMetrics
from .constants import (
    ACT_IDX,
    ACTION_RE,
    CAMERA_DIRECTIONS,
    CAMERA_DISTANCE,
    DIFFICULTY_PRESETS,
    NUM_VIEWPOINTS,
    OBJECT_CENTER,
    ViewState,
)
from .voxel_utils import (
    apply_visibility_by_count,
    compensate_instancer_env_offset,
    validate_null_prototype,
    find_point_instancer,
)


class ActiveClosureEnv(BaseSpatialEnv):
    """Active Closure environment — identify a partially-hidden voxel object.

    Agent can switch viewpoints, reveal hidden voxels, or finalize a category guess via ``done``.
    """

    cfg: ActiveClosureEnvCfg

    def __init__(self, cfg: ActiveClosureEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # Apply difficulty presets (after hydra overrides, before scene construction)
        if cfg.difficulty in DIFFICULTY_PRESETS:
            cfg.removal_rate = DIFFICULTY_PRESETS[cfg.difficulty]

        # Asset setup — build per-env flat list (repeats share the same entry)
        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
            )
            cfg.scene.target_object.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths, random_choice=False,
            )

        super().__init__(cfg, render_mode, **kwargs)

        n = self.num_envs
        oc = torch.tensor(OBJECT_CENTER, device=self.device)

        # Pre-compute viewpoint table: (NUM_VIEWPOINTS, 3) eye positions in local frame
        self._viewpoint_table = torch.zeros(NUM_VIEWPOINTS, 3, device=self.device)
        for i, d in enumerate(CAMERA_DIRECTIONS):
            self._viewpoint_table[i] = torch.tensor(d, device=self.device) * CAMERA_DISTANCE + oc

        # STATE: viewpoint + reveal pointer (how many voxels along ``_voxel_perm`` are visible).
        self._current_view = torch.zeros(n, device=self.device, dtype=torch.long)
        self._visible_count = torch.zeros(n, device=self.device, dtype=torch.long)
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._submitted_label_idx = torch.full((n,), -1, device=self.device, dtype=torch.long)

        # Per-env voxel total + PointInstancer path + reveal permutation (cached lazily on first reset).
        self._num_voxels: list[int] = []
        self._instancer_paths: list[str] = []
        self._voxel_perm: list[torch.Tensor] = []
        self._instancers_cached = False
        self._voxel_gens = make_per_env_torch_generators(self, "voxel", device="cpu")

        # Read category options from manifest meta per env. Required keys:
        #   meta["options"]    — list[str], 2-26 candidate labels (A, B, …).
        #   meta["answer_idx"] — int, 0-based index into ``options``.
        for e in self._entries_per_env:
            missing = [k for k in ("options", "answer_idx") if k not in e.meta]
            if missing:
                raise KeyError(
                    f"ActiveClosureEnv: manifest entry {e.id!r} is missing required "
                    f"meta keys {missing}. Re-run preprocessing so each entry has "
                    f"`options: list[str]` and `answer_idx: int`."
                )
        self._category_options: list[list[str]] = [
            e.meta["options"] for e in self._entries_per_env
        ]
        self._target_label_idx = torch.tensor(
            [e.meta["answer_idx"] for e in self._entries_per_env],
            device=self.device, dtype=torch.long,
        )

    # -- Required overrides --

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Process ``(N, 2) = [act, arg]``; visibility writes live in :meth:`commit_states`."""
        act = actions[:, 0].long()
        arg = actions[:, 1].long()

        is_view = act == ACT_IDX["view"]
        self._current_view[is_view] = arg[is_view].clamp(0, NUM_VIEWPOINTS - 1)

        # Reveal: advance pointer by one chunk; flag failure once fully visible.
        is_reveal = act == ACT_IDX["reveal"]
        already_full = self._visible_count >= self._num_voxels_t
        can_reveal = is_reveal & ~already_full
        action_failed = is_reveal & already_full
        new_count = torch.minimum(
            self._visible_count + self._reveal_step_t, self._num_voxels_t,
        )
        self._visible_count = torch.where(can_reveal, new_count, self._visible_count)

        is_done = act == ACT_IDX["done"]
        self._submitted_label_idx[is_done] = arg[is_done]
        self._done_requested[is_done] = True

        return {"action_failed": action_failed}

    def _apply_action(self) -> None:
        pass  # no physics — visibility + camera only

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminated when agent submits; success = correct answer."""
        terminated = self._done_requested
        truncated = self.episode_length_buf >= self.max_episode_length
        self._step_info["success"] = terminated & (
            self._submitted_label_idx == self._target_label_idx
        )
        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Reset envs: pick random viewpoint, reset visibility, update camera."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        if not self._instancers_cached:
            self._cache_instancers()

        ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        self._current_view[ids] = torch.randint(
            0, NUM_VIEWPOINTS, (len(env_ids),), device=self.device,
        )
        self._done_requested[ids] = False
        self._submitted_label_idx[ids] = -1
        self._visible_count[ids] = (
            self._num_voxels_t[ids].float() * (1.0 - self.cfg.removal_rate)
        ).long()

        self.commit_states(ids)
        self._sync_and_render()

    # -- Factory & info --

    def create_metrics(self) -> ActiveClosureMetrics:
        """Factory: return Active Closure metrics calculator."""
        return ActiveClosureMetrics()

    def create_vlm_env(self) -> ActiveClosureVLMEnv:
        """Factory: return the Active Closure VLM env."""
        return ActiveClosureVLMEnv(self, ActiveClosureVLMEnvCfg())

    def episode_info(self) -> dict:
        """Per-env privileged info: correct category, options, visibility."""
        categories, options = [], []
        for i in range(self.num_envs):
            opts = self._category_options[i]
            categories.append(opts[self._target_label_idx[i].item()])
            options.append(opts)
        return {"gt_category": categories, "category_options": options}

    def get_visibility_pct(self, env_id: int) -> float:
        """Current visible-voxel fraction (used in observation text)."""
        nv = self._num_voxels[env_id]
        return int(self._visible_count[env_id].item()) / nv if nv else 1.0

    def initial_visible_count(self, env_id: int) -> int:
        """Voxels visible at episode start: ``nv * (1 - removal_rate)``."""
        return int(self._num_voxels[env_id] * (1.0 - self.cfg.removal_rate))

    # -- State I/O --

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[ViewState]:
        """Read per-env ``(current_view, visible_count)`` as :class:`ViewState`."""
        return ViewState.from_tensors(
            {"current_view": self._current_view, "visible_count": self._visible_count},
            self._to_env_ids(env_ids),
        )

    def set_states(
        self, states: Sequence[ViewState], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Buffer ``(view, visible_count)`` — no sim writes.

        Visible count is clamped per-env to that env's voxel total so
        downstream :meth:`commit_states` sees a well-formed reveal pointer.
        """
        ids = self._to_env_ids(env_ids)
        packed = ViewState.to_tensors(states, self.device)
        self._current_view[ids] = packed["current_view"].clamp(0, NUM_VIEWPOINTS - 1)
        self._visible_count[ids] = torch.minimum(
            packed["visible_count"].clamp(min=0), self._num_voxels_t[ids],
        )

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Flush buffered view and visibility to sim."""
        ids = self._to_env_ids(env_ids)
        for i in ids.tolist():
            self._apply_env_visibility(i)
        self._update_camera_poses()

    # -- Internal helpers --

    def _update_camera_poses(self) -> None:
        """Update all camera poses based on current viewpoint selection."""
        set_camera_view_from_env(
            self.scene["camera"], self.scene.env_origins,
            eye_local=self._viewpoint_table[self._current_view],
            target_local=OBJECT_CENTER,
        )

    def _cache_instancers(self) -> None:
        """Cache PointInstancer paths, voxel counts, and per-env reveal permutations.

        Called lazily once. Also compensates for the PointInstancer double-
        transform in cloned envs and ensures each instancer has the null
        prototype required for visibility toggling.
        """
        self._instancer_paths = [""] * self.num_envs
        self._num_voxels = [0] * self.num_envs
        self._voxel_perm = [torch.empty(0, dtype=torch.long)] * self.num_envs
        for env_id in range(self.num_envs):
            env_path = self.scene.env_prim_paths[env_id]
            path = find_point_instancer(self.sim.stage, f"{env_path}/target_object")
            self._instancer_paths[env_id] = path
            if not path:
                continue
            origin = self.scene.env_origins[env_id]
            compensate_instancer_env_offset(
                self.sim.stage, path,
                (origin[0].item(), origin[1].item(), origin[2].item()),
            )
            validate_null_prototype(self.sim.stage, path)
            instancer = UsdGeom.PointInstancer(self.sim.stage.GetPrimAtPath(path))
            positions = instancer.GetPositionsAttr().Get()
            nv = len(positions) if positions else 0
            self._num_voxels[env_id] = nv
            self._voxel_perm[env_id] = torch.randperm(
                nv, generator=self._voxel_gens[env_id],
            )
        # Tensor views for batched step_states; episode-constant once cached.
        # Reveal step matches scalar ``_reveal_step``: ``max(1, int(nv * frac))``.
        self._num_voxels_t = torch.tensor(
            self._num_voxels, device=self.device, dtype=torch.long,
        )
        self._reveal_step_t = (
            self._num_voxels_t.float() * self.cfg.reveal_fraction
        ).long().clamp(min=1)
        self._instancers_cached = True

    def _reveal_step(self, env_id: int) -> int:
        """Voxels revealed per ``reveal`` action; at least 1 once any voxels exist."""
        return max(1, int(self._num_voxels[env_id] * self.cfg.reveal_fraction))

    def _apply_env_visibility(self, env_id: int) -> None:
        """Show the first ``_visible_count`` voxels of the per-env reveal permutation."""
        nv = self._num_voxels[env_id]
        if nv == 0 or not self._instancer_paths[env_id]:
            return
        apply_visibility_by_count(
            self.sim.stage, self._instancer_paths[env_id],
            self._voxel_perm[env_id], int(self._visible_count[env_id].item()),
        )


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class ActiveClosureVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Active Closure — parses view/reveal/done commands."""

    cfg: ActiveClosureVLMEnvCfg
    env: ActiveClosureEnv

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse ``view N`` / ``reveal`` / ``done LETTER``; ``extras = [argument]``.

        Prefers the content of ``<answer>...</answer>``; falls back to scanning
        the full reply so models that omit the tag still work.
        """
        scope = extract_answer_tag(text) or text
        match = ACTION_RE.search(scope.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        arg = match.group(2)
        if name == "view" and arg and arg.isdigit():
            return {"action": "view", "extras": [float(max(0, int(arg) - 1))]}
        if name == "reveal":
            return {"action": "reveal", "extras": [0.0]}
        if name == "done" and arg and len(arg) == 1 and arg.isalpha():
            return {"action": "done", "extras": [float(ord(arg.upper()) - ord("A"))]}
        return {"action": None}

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format text prompt with image placeholder and status info."""
        step = self.env.episode_length_buf[env_idx].item()
        vis_pct = int(self.env.get_visibility_pct(env_idx) * 100)
        view_num = self.env._current_view[env_idx].item() + 1  # 0-indexed → 1-indexed

        if step == 0:
            options = self.env._category_options[env_idx]
            option_str = ", ".join(
                f"[{chr(ord('A') + i)}] {cat}" for i, cat in enumerate(options)
            )
            return (
                f"{IMAGE_PLACEHOLDER}\n"
                f"Categories: {option_str}\n"
                f"Visibility: {vis_pct}% | View: {view_num}"
            )

        rejected = info.get("action_failed")
        prefix = ""
        if rejected is not None and bool(rejected[env_idx].item()):
            prefix = "(reveal failed: already fully visible.) "
        return f"{prefix}{IMAGE_PLACEHOLDER} [view: {view_num}, visibility: {vis_pct}%]"

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Remind the agent of the valid grammar; include the current view."""
        vis_pct = int(self.env.get_visibility_pct(env_idx) * 100)
        view_num = self.env._current_view[env_idx].item() + 1
        return (
            f"Unparseable. Use view N / reveal / done LETTER. "
            f"{IMAGE_PLACEHOLDER} [view: {view_num}, visibility: {vis_pct}%]"
        )

    @staticmethod
    def sample_random_action(env_idx: int, rng: random.Random) -> str:
        """Sample a ``reveal`` or ``view N`` action.

        Excludes ``done X`` — random submission isn't a meaningful baseline
        """
        return rng.choice(["reveal", f"view {rng.randint(1, NUM_VIEWPOINTS)}"])

