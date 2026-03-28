"""ActiveClosure task — Env and VLM Env (multi-turn voxel object identification)."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from pxr import UsdGeom

from spatial_gym.core import BaseSpatialEnv, BaseVLMEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils.seed import derive_seed
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .active_closure_env_cfg import ActiveClosureEnvCfg, ActiveClosureVLMEnvCfg
from .active_closure_metrics import ActiveClosureMetrics
from .constants import (
    ACTION_REVEAL,
    ACTION_SUBMIT,
    ACTION_VIEW,
    DIFFICULTY_PRESETS,
    NUM_VIEWPOINTS,
    OBJECT_CENTER,
    VIEW_DIRS,
)
from .voxel_utils import (
    apply_visibility,
    compensate_instancer_env_offset,
    validate_null_prototype,
    find_point_instancer,
    randomize_visibility,
    reveal_voxels,
)


class ActiveClosureEnv(BaseSpatialEnv):
    """Active Closure environment — identify a partially-hidden voxel object.

    Agent can switch viewpoints, reveal hidden voxels, or submit a category guess.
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
        for i, d in enumerate(VIEW_DIRS):
            self._viewpoint_table[i] = torch.tensor(d, device=self.device) * cfg.camera_distance + oc

        # State buffers
        self._current_view = torch.zeros(n, device=self.device, dtype=torch.long)
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)
        self._submitted_label_idx = torch.full((n,), -1, device=self.device, dtype=torch.long)

        # Voxel visibility (lazily initialized in first _reset_idx)
        self._num_voxels: list[int] = []
        self._visible_mask: list[torch.Tensor] = []
        self._instancer_paths: list[str] = []
        self._instancers_cached = False

        # Read category options from manifest meta per env.
        # Preprocessing must include: meta.options (list[str]), meta.answer_idx (int)
        # self._category_options: list[list[str]] = [
        #     e.meta["options"] for e in self._entries_per_env
        # ]
        # self._target_label_idx = torch.tensor(
        #     [e.meta["answer_idx"] for e in self._entries_per_env],
        #     device=self.device, dtype=torch.long,
        # )
        self._category_options: list[list[str]] = [
            e.meta.get("options", [0, 1, 2, 3]) for e in self._entries_per_env
        ]
        self._target_label_idx = torch.tensor(
            [e.meta.get("answer_idx", 0) for e in self._entries_per_env],
            device=self.device, dtype=torch.long,
        )

        # Per-env RNGs — repeats of the same variation share the same seed
        self._voxel_gens = [
            torch.Generator(device="cpu").manual_seed(
                derive_seed(cfg.seed, "voxel", self._variation_ids[i].item())
            )
            for i in range(n)
        ]

    # -- Required overrides --

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process actions: (N, 2) — [action_index, argument]."""
        self.actions = actions.clone()
        act = actions[:, 0].long()
        arg = actions[:, 1].long()

        self._current_view[act == ACTION_VIEW] = arg[act == ACTION_VIEW].clamp(0, NUM_VIEWPOINTS - 1)

        for eid in (act == ACTION_REVEAL).nonzero(as_tuple=True)[0].tolist():
            self._do_reveal(eid)

        submit = act == ACTION_SUBMIT
        self._submitted_label_idx[submit] = arg[submit]
        self._done_requested[submit] = True

        self._update_camera_poses()

    def _apply_action(self) -> None:
        pass  # no physics — visibility + camera only

    def _get_observations(self) -> dict:
        """Return single image per env (current view of the object)."""
        camera_rgb = self.scene["camera"].data.output["rgb"][..., :3]  # (N, H, W, 3)
        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs, "image": camera_rgb}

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
        """Reset envs: randomize visibility, pick random viewpoint, update camera."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        if not self._instancers_cached:
            self._cache_instancers()

        ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)

        for eid in env_ids:
            self._do_randomize_visibility(eid)

        self._current_view[ids] = torch.randint(
            0, NUM_VIEWPOINTS, (len(env_ids),), device=self.device,
        )
        self._done_requested[ids] = False
        self._submitted_label_idx[ids] = -1

        self._update_camera_poses()
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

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
        """Return current visibility percentage for an env."""
        nv = self._num_voxels[env_id]
        return self._visible_mask[env_id].sum().item() / nv if nv else 1.0

    # -- Internal helpers --

    def _update_camera_poses(self) -> None:
        """Update all camera poses based on current viewpoints."""
        eye = self.scene.env_origins + self._viewpoint_table[self._current_view]
        target = self.scene.env_origins + torch.tensor(OBJECT_CENTER, device=self.device)
        self.scene["camera"].set_world_poses_from_view(eye, target)

    def _cache_instancers(self) -> None:
        """Cache PointInstancer prim paths and voxel counts per env.

        Also compensates for the PointInstancer double-transform issue in
        cloned Omniverse environments (env origin applied twice) and ensures
        each instancer has a null prototype for visibility toggling.
        """
        self._instancer_paths = [""] * self.num_envs
        self._num_voxels = [0] * self.num_envs

        for env_id in range(self.num_envs):
            env_path = self.scene.env_prim_paths[env_id]
            path = find_point_instancer(self.sim.stage, f"{env_path}/target_object")
            self._instancer_paths[env_id] = path
            if path:
                origin = self.scene.env_origins[env_id]
                compensate_instancer_env_offset(
                    self.sim.stage, path,
                    (origin[0].item(), origin[1].item(), origin[2].item()),
                )
                validate_null_prototype(self.sim.stage, path)
                instancer = UsdGeom.PointInstancer(self.sim.stage.GetPrimAtPath(path))
                positions = instancer.GetPositionsAttr().Get()
                self._num_voxels[env_id] = len(positions) if positions else 0

        self._visible_mask = [
            torch.ones(self._num_voxels[i], dtype=torch.bool)
            for i in range(self.num_envs)
        ]
        self._instancers_cached = True

    def _do_randomize_visibility(self, env_id: int) -> None:
        """Reset visibility: hide removal_rate fraction of voxels."""
        nv = self._num_voxels[env_id]
        if nv == 0:
            return
        self._visible_mask[env_id] = randomize_visibility(
            nv, self.cfg.removal_rate, self._voxel_gens[env_id],
        )
        self._apply_env_visibility(env_id)

    def _do_reveal(self, env_id: int) -> None:
        """Reveal a fraction of currently hidden voxels."""
        nv = self._num_voxels[env_id]
        if nv == 0:
            return
        reveal_voxels(
            self._visible_mask[env_id], nv,
            self.cfg.reveal_fraction, self._voxel_gens[env_id],
        )
        self._apply_env_visibility(env_id)

    def _apply_env_visibility(self, env_id: int) -> None:
        """Write current visibility mask to the PointInstancer via protoIndices."""
        if self._instancer_paths[env_id]:
            apply_visibility(
                self.sim.stage, self._instancer_paths[env_id],
                self._visible_mask[env_id],
            )


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------

class ActiveClosureVLMEnv(BaseVLMEnv):
    """VLM env for Active Closure — parses view/reveal/submit commands."""

    cfg: ActiveClosureVLMEnvCfg
    env: ActiveClosureEnv

    _VIEW_RE = re.compile(r'view\s+(\d+)', re.IGNORECASE)
    _SUBMIT_RE = re.compile(r'submit\s+([A-Za-z])', re.IGNORECASE)

    def parse_action(self, text: str) -> dict:
        """Parse VLM text into action dict.

        Examples:
            "view 3" → {"action": "view", "argument": 2}  (1-indexed → 0-indexed)
            "reveal" → {"action": "reveal", "argument": 0}
            "submit A" → {"action": "submit", "argument": 0}
        """
        text = text.strip().lower()

        # Submit
        m = self._SUBMIT_RE.search(text)
        if m:
            letter = m.group(1).upper()
            return {"action": "submit", "argument": ord(letter) - ord('A')}

        # View
        m = self._VIEW_RE.search(text)
        if m:
            viewpoint = int(m.group(1))
            return {"action": "view", "argument": max(0, viewpoint - 1)}  # 1-indexed → 0-indexed

        # Reveal
        if "reveal" in text:
            return {"action": "reveal", "argument": 0}

        return {"action": "noop", "argument": 0}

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

        return f"{IMAGE_PLACEHOLDER} [view: {view_num}, visibility: {vis_pct}%]"

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random valid text action."""
        choices = ["reveal", f"view {random.randint(1, NUM_VIEWPOINTS)}"]
        options = self.env._category_options[env_idx]
        if options:
            choices.append(f"submit {chr(ord('A') + random.randint(0, len(options) - 1))}")
        return random.choice(choices)

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions to (N, 2) tensor — [action_index, argument]."""
        action_set = self.cfg.action_set
        rows: list[list[float]] = []
        parsed_actions: list[str] = []
        for t in text_actions:
            parsed = self.parse_action(t)
            action = parsed["action"]
            argument = parsed["argument"]
            idx = action_set.index(action) if action in action_set else 0
            rows.append([float(idx), float(argument)])
            parsed_actions.append(action_set[idx])
        tensor = torch.tensor(rows, device=self.env.device, dtype=torch.float32)
        return tensor, parsed_actions
