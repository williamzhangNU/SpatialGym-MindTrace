"""NovelPathDiscovery task — Env and VLMEnv for shorter-than-demo navigation."""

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
    WalkableData,
    configure_lighting,
    load_variation,
)

from .constants import (
    ACT_IDX,
    ACTION_RE,
    ACTION_SPACE,
    K_MAX,
    K_MAX_KEYFRAMES,
    KEYFRAME_FORWARD_CAP,
    MAX_STEP_RATIO,
    TOKEN_SEP_RE,
)
from .demo_utils import extract_keyframes, format_executed
from .novel_path_discovery_env_cfg import (
    NovelPathDiscoveryEnvCfg,
    NovelPathDiscoveryVLMEnvCfg,
)
from .novel_path_discovery_metrics import NovelPathDiscoveryMetrics


def sample_pair_for_tier(
    pairs: list[dict],
    tier: int,
    generator: torch.Generator,
    device: torch.device,
) -> dict:
    """Sample one NPD pair tagged with ``tier`` from the variation's pairs list."""
    if not pairs:
        raise RuntimeError("No precomputed NPD pairs available.")
    matching = [p for p in pairs if p["tier"] == tier]
    if not matching:
        raise RuntimeError(f"No NPD pairs for difficulty tier {tier}.")
    pi = int(torch.randint(
        0, len(matching), (1,), device=device, generator=generator,
    ).item())
    return matching[pi]


class NovelPathDiscoveryEnv(BaseSpatialEnv):
    """Novel Path Discovery environment.

    Agent observes ``K`` demo keyframe images of a suboptimal Start→Goal tour
    at turn 0, then issues comma-separated action sequences (up to ``K_MAX``
    per turn) to reach the Goal along a path *shorter than the demo*. No
    ``done`` action — episode auto-terminates on Goal entry.

    Per-variation walkable + visibility data lives in
    :mod:`spatial_gym.environmental.utils.scene`; tensor-batched forward
    kinematics with goal-check live in
    :mod:`spatial_gym.environmental.utils.navigation`.

    Actions ``(N, ACTION_SPACE)`` — ``K_MAX`` ``[action_idx, multiplier]``
    pairs flat per row: ``[act_0, mult_0, ..., act_K-1, mult_K-1]``
    (NOOP-padded; see :mod:`.constants` for ``K_MAX`` / ``ACTION_SPACE``).
    """

    cfg: NovelPathDiscoveryEnvCfg

    def __init__(
        self, cfg: NovelPathDiscoveryEnvCfg, render_mode: str | None = None, **kwargs,
    ) -> None:
        # Keep ``episode_length_s`` in sync with ``max_episode_steps`` so
        # DirectRLEnv truncation never fires before the orchestrator cap.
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
        configure_lighting(
            cfg, next(iter(dataset_types)), prim_prefix="NovelPathDiscovery",
        )

        super().__init__(cfg, render_mode, **kwargs)

        n, device = self.num_envs, self.device

        # STATE: agent SE(2) on the walkable grid.
        self._pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._yaw_idx = torch.zeros(n, device=device, dtype=torch.long)
        # Episode constants set in _reset_idx.
        self._goal_pos_idx = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._goal_yaw_idx = torch.zeros(n, device=device, dtype=torch.long)
        self._L_opt = torch.zeros(n, device=device, dtype=torch.long)
        self._L_demo = torch.zeros(n, device=device, dtype=torch.long)
        self._max_step = torch.zeros(n, device=device, dtype=torch.long)

        # Latched flags + counters.
        self._goal_entered = torch.zeros(n, device=device, dtype=torch.bool)
        self._step_count = torch.zeros(n, device=device, dtype=torch.long)
        self._turn_count = torch.zeros(n, device=device, dtype=torch.long)

        # Demo image buffer (variable K_i ≤ K_MAX_KEYFRAMES per env).
        self._demo_images = torch.zeros(
            n, K_MAX_KEYFRAMES, cfg.camera_height, cfg.camera_width, 3,
            device=device, dtype=torch.uint8,
        )
        self._demo_K_count = torch.zeros(n, device=device, dtype=torch.long)
        # Keyframe labels are short strings, kept as a Python list (not tensor).
        self._demo_labels: list[list[str]] = [[] for _ in range(n)]

        # Per-variation walkable data + padded adjacency stack. Visibility
        # is consumed at preprocess time only — the runtime metric is
        # success × path_eff × turn_eff and never reads ``fov_iou``.
        self._var_data: dict[int, WalkableData] = {}
        self._grid_step: float = 0.25
        self._adj_t_stack, self._adj_offsets = self._preload_variations(unique_entries)

        self._yaw_angles = torch.tensor(YAW_ANGLES, device=device, dtype=torch.float32)

        # Per-env RNGs; repeats of one variation share a seed (same demo pair).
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
                    "L_opt": int(self._L_opt[i].item()),
                    "L_demo": int(self._L_demo[i].item()),
                    "max_step": int(self._max_step[i].item()),
                }
                for i in range(self.num_envs)
            ]
        }

    def create_metrics(self) -> NovelPathDiscoveryMetrics:
        """Factory: return Novel Path Discovery metrics calculator."""
        return NovelPathDiscoveryMetrics()

    def create_vlm_env(self) -> NovelPathDiscoveryVLMEnv:
        """Factory: return the Novel Path Discovery VLM env."""
        return NovelPathDiscoveryVLMEnv(self, NovelPathDiscoveryVLMEnvCfg())

    # -- Step hooks --

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Apply up to ``K_MAX`` actions per turn via a column loop with goal-check.

        Tensor row layout: ``[act_0, mult_0, act_1, mult_1, ..., act_K-1, mult_K-1]``.
        For each column: forward envs go through ``apply_forward_tensor`` with
        ``check_goal=True`` (asymmetric blocked-revert vs goal-stop partial-walk);
        turn envs rotate yaw in place. Active mask short-circuits on blocked or
        goal-entered, so subsequent columns skip those envs.
        """
        N = self.num_envs
        device = self.device
        act_idx_cols = actions[:, 0::2].long()
        mult_cols = actions[:, 1::2].long().clamp(min=0)

        blocked = torch.zeros(N, dtype=torch.bool, device=device)
        new_goal_this_turn = torch.zeros(N, dtype=torch.bool, device=device)
        walked_total = torch.zeros(N, dtype=torch.long, device=device)

        move_idx = ACT_IDX["move_forward"]
        left_idx = ACT_IDX["turn_left"]
        right_idx = ACT_IDX["turn_right"]
        back_idx = ACT_IDX["turn_back"]

        for k in range(K_MAX):
            act_k = act_idx_cols[:, k]
            mult_k = mult_cols[:, k]
            is_noop = act_k == 0
            # Per-pair step budget enforced here, not only per-turn in
            # ``_get_dones``: a multi-action turn must not overshoot
            # ``max_step = ⌈0.85 · L_demo⌉``. ``budget_left`` is the number of
            # steps the agent may still take this episode.
            budget_left = self._max_step - self._step_count - walked_total
            active = (~is_noop & ~blocked & ~new_goal_this_turn
                      & ~self._goal_entered & (budget_left > 0))
            if not active.any():
                break

            is_move = active & (act_k == move_idx)
            is_left = active & (act_k == left_idx)
            is_right = active & (act_k == right_idx)
            is_back = active & (act_k == back_idx)
            is_turn = is_left | is_right | is_back

            if is_move.any():
                # Clamp the forward count to the remaining budget so a single
                # ``move_forward N`` cannot step past ``max_step``.
                mult_eff = torch.minimum(mult_k, budget_left.clamp(min=0))
                new_pos, blk, ge, walked = apply_forward_tensor(
                    self._pos_idx, self._yaw_idx, mult_eff, is_move,
                    self._variation_ids, self._adj_t_stack, self._adj_offsets,
                    check_goal=True, goal_pos=self._goal_pos_idx,
                )
                self._pos_idx = new_pos
                blocked = blocked | blk
                new_goal_this_turn = new_goal_this_turn | ge
                walked_total = walked_total + walked

            if is_turn.any():
                # Multiplier on turns is rejected at parse — one rotation per token.
                delta = is_left.long() - is_right.long() + 2 * is_back.long()
                self._yaw_idx = (self._yaw_idx + delta) % 4
                walked_total = walked_total + is_turn.long()

        self._step_count = self._step_count + walked_total
        self._turn_count = self._turn_count + 1
        self._goal_entered = self._goal_entered | new_goal_this_turn

        return {
            "action_failed": blocked,
            "extras": {
                "walked_cells": walked_total,
                "turn_count": self._turn_count.clone(),
                "step_count": self._step_count.clone(),
            },
        }

    def _apply_action(self) -> None:
        pass  # kinematics only — poses written by commit_states

    def _get_observations(self) -> dict:
        """Return ``(N, K_MAX_KEYFRAMES + 1, H, W, 3) uint8``: demo frames + current view.

        First ``K_MAX_KEYFRAMES`` columns are the demo frames (zero-padded
        for envs whose ``K_count < K_MAX_KEYFRAMES``); the last column is the
        current view. VLMEnv's ``_extract_images`` slices per-env to the
        right K based on the turn.
        """
        obs = super()._get_observations()  # current: (N, 1, H, W, 3) float
        current = to_uint8_rgb(obs["image"])
        obs["image"] = torch.cat([self._demo_images, current], dim=1)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Placeholder reward (0)."""
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminate on Goal entry; truncate when per-pair step budget exhausted.

        ``truncated = step_count >= max_step`` is the latched form: ``step_count``
        is monotonically non-decreasing (``step_states`` only adds ``walked_total``),
        so the inequality flips True once and never back — equivalent to
        ``flag |= cond`` without the extra buffer.
        """
        terminated = self._goal_entered
        truncated = self._step_count >= self._max_step
        # clone() — DirectRLEnv auto-reset after `_get_dones` clears `_goal_entered`;
        # aliasing here would zero info["success"] before the orchestrator reads it.
        self._step_info["success"] = terminated.clone()
        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Sample one demo pair per env, render K keyframes, leave at Start state."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        tier = self.cfg.difficulty

        # Sample one pair per reset env + extract keyframes.
        keyframe_lists: list[list[tuple[tuple[int, int, int], str]]] = []
        inits_list: list[list[int]] = []
        goals_list: list[list[int]] = []
        l_opt_list: list[int] = []
        l_demo_list: list[int] = []
        for idx in env_ids:
            var_id = int(self._variation_ids[idx].item())
            pair = sample_pair_for_tier(
                self._var_data[var_id].pairs,
                tier, self._pose_gens[idx], self.device,
            )
            inits_list.append(pair["init"])
            goals_list.append(pair["goal"])
            l_opt_list.append(int(pair["L_opt"]))
            l_demo_list.append(int(pair["L_demo"]))
            keyframe_lists.append(extract_keyframes(
                pair["demo_path"], cap=KEYFRAME_FORWARD_CAP,
            ))

        inits_t = torch.tensor(inits_list, device=self.device, dtype=torch.long)
        goals_t = torch.tensor(goals_list, device=self.device, dtype=torch.long)
        self._goal_pos_idx[env_ids_t] = goals_t[:, :2]
        self._goal_yaw_idx[env_ids_t] = goals_t[:, 2]
        self._L_opt[env_ids_t] = torch.tensor(l_opt_list, device=self.device, dtype=torch.long)
        self._L_demo[env_ids_t] = torch.tensor(l_demo_list, device=self.device, dtype=torch.long)

        # Per-pair max_step = ⌈MAX_STEP_RATIO × L_demo⌉.
        max_step_t = torch.ceil(
            self._L_demo[env_ids_t].float() * MAX_STEP_RATIO
        ).long().clamp(min=1)
        self._max_step[env_ids_t] = max_step_t

        # Reset counters / flags / demo buffer.
        self._step_count[env_ids_t] = 0
        self._turn_count[env_ids_t] = 0
        self._goal_entered[env_ids_t] = False
        self._demo_images[env_ids_t] = 0

        K_counts = [len(kfs) for kfs in keyframe_lists]
        max_K_seen = max(K_counts) if K_counts else 0
        # Buffer cap is the theoretical worst case (L_demo ≤ 21 → K ≤ 22);
        # raise rather than clip so a demo-gen regression is surfaced.
        if max_K_seen > K_MAX_KEYFRAMES:
            raise RuntimeError(
                f"Demo has {max_K_seen} keyframes > K_MAX_KEYFRAMES={K_MAX_KEYFRAMES}; "
                "preprocess emitted a pair outside the expected L_demo window."
            )
        self._demo_K_count[env_ids_t] = torch.tensor(
            K_counts, device=self.device, dtype=torch.long,
        )
        for idx, kfs in zip(env_ids, keyframe_lists):
            self._demo_labels[idx] = [lbl for _, lbl in kfs]

        # K-pass demo render: at pass k each env with K_count > k renders its
        # k-th keyframe. ``_sync_and_render`` renders all envs in batch, so
        # idle envs are simply not written into ``_demo_images`` this pass.
        for k in range(max_K_seen):
            active_envs: list[int] = []
            states: list[tuple[int, int, int]] = []
            for e, kfs in zip(env_ids, keyframe_lists):
                if len(kfs) > k:
                    active_envs.append(e)
                    states.append(kfs[k][0])
            if not active_envs:
                break
            active_t = torch.tensor(active_envs, device=self.device, dtype=torch.long)
            states_t = torch.tensor(states, device=self.device, dtype=torch.long)
            self._pos_idx[active_t] = states_t[:, :2]
            self._yaw_idx[active_t] = states_t[:, 2]
            self.commit_states(active_t)
            self._sync_and_render()
            rgb = to_uint8_rgb(self.scene["camera"].data.output["rgb"][..., :3])
            self._demo_images[active_t, k] = rgb[active_t]

        # Final pass: leave each env at its Start state (= first keyframe).
        self._pos_idx[env_ids_t] = inits_t[:, :2]
        self._yaw_idx[env_ids_t] = inits_t[:, 2]
        self.commit_states(env_ids_t)
        self._sync_and_render()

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
            # A single ``_grid_step`` lets ``episode_info()`` convert
            # ``goal_pos_idx`` back to metres; mismatched grids indicate a
            # corrupted manifest.
            if var_id == 0:
                self._grid_step = wd.step
            elif wd.step != self._grid_step:
                raise RuntimeError(
                    f"Mixed grid steps in manifest: variation {var_id} "
                    f"({entry.id}) has step={wd.step}, expected {self._grid_step}"
                )
            per_var_adj[var_id] = build_adjacency_tensor(wd, self.device)

        if len(unique_entries) != self.cfg.num_variations:
            raise RuntimeError(
                f"NPD manifest produced {len(unique_entries)} unique scene entries "
                f"after dedup-by-id but cfg.num_variations={self.cfg.num_variations}. "
                f"Manifest likely has fewer distinct scenes than requested variations."
            )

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
        """Set TiledCamera world poses from current ``_pos_idx`` / ``_yaw_idx``.

        Builds per-env eye/target tensors over all envs and lets
        :func:`set_camera_view_from_env` slice by ``env_ids``; pre-slicing
        here would cause a double-slice index error inside the helper.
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


def _parse_sequence(text: str) -> list[tuple[str, int]] | None:
    """Parse a comma-separated action sequence into ``[(name, multiplier), ...]``.

    Returns ``None`` on any failure: empty input, more than ``K_MAX`` tokens,
    an illegal token, a multiplier on a non-``move_forward`` action, or
    ``move_forward`` with ``mult < 1``.
    """
    scope = extract_answer_tag(text) or text
    tokens = [t for t in TOKEN_SEP_RE.split(scope.strip()) if t.strip()]
    if not tokens or len(tokens) > K_MAX:
        return None
    parsed: list[tuple[str, int]] = []
    for tok in tokens:
        m = ACTION_RE.fullmatch(tok.strip())
        if not m:
            return None
        name = m.group(1).lower()
        arg = m.group(2)
        # Strict: only ``move_forward`` accepts an integer multiplier — silent
        # dropping (e.g. ``turn_left 3``) would mask grammar errors.
        if arg is not None and name != "move_forward":
            return None
        mult = int(arg) if arg else 1
        if mult < 1:
            return None
        parsed.append((name, mult))
    return parsed


class NovelPathDiscoveryVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Novel Path Discovery — parses sequence text commands.

    Each turn the agent submits up to ``K_MAX`` comma-separated actions. The
    full sequence is encoded into a wide ``(action_idx, multiplier)``-pair
    tensor and stored per-env so per-turn feedback can show what executed vs
    what got blocked.
    """

    cfg: NovelPathDiscoveryVLMEnvCfg

    def __init__(self, env: NovelPathDiscoveryEnv, cfg: NovelPathDiscoveryVLMEnvCfg) -> None:
        super().__init__(env, cfg)
        # ``_last_sequence`` is populated as a side-effect of ``parse_action`` and
        # read by ``format_observation``. Custom rollouts that bypass
        # ``BaseMultiTurnVLMEnv._text_to_tensor`` must call ``parse_action`` per
        # env before reading ``_last_sequence`` or feedback will be stale.
        self._last_sequence: list[list[tuple[str, int]] | None] = [None] * self.num_envs

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Return ``{"action": <first_name>, "extras": [mult_0, act_1, mult_1, ...]}``.

        The base uses ``action`` (= first token name) for column 0 of the
        wide action tensor and fills columns 1…``action_space − 1`` from
        ``extras``.

        Side-effect: stores the parsed sequence in ``self._last_sequence[env_idx]``
        so ``format_observation`` can describe what executed. Must be called
        exactly once per env per step.
        """
        seq = _parse_sequence(text)
        self._last_sequence[env_idx] = seq
        if seq is None:
            return {"action": None}
        first_name, first_mult = seq[0]
        extras: list[float] = [float(first_mult)]
        for name, mult in seq[1:]:
            extras.append(float(ACT_IDX[name]))
            extras.append(float(mult))
        # Pad to length ``ACTION_SPACE − 1`` with NOOP (act_idx=0, mult=0).
        while len(extras) < ACTION_SPACE - 1:
            extras.append(0.0)
        return {"action": first_name, "extras": extras}

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Turn 0 → first ``K_count`` demo frames; turn N ≥ 1 → single current view.

        Overrides base ``_extract_images`` to slice in tensor space before the
        D2H copy. The base would ``.cpu().numpy()`` the full
        ``(N, K_MAX_KEYFRAMES + 1, H, W, 3)`` batch — for turn ≥ 1 that copies
        ``K_MAX_KEYFRAMES`` unused demo frames per env.
        """
        batch = obs["image"]
        ep_lens = self.env.episode_length_buf.cpu().tolist()
        k_counts = self.env._demo_K_count.cpu().tolist()
        out: list[list[np.ndarray]] = []
        for i in range(self.num_envs):
            if ep_lens[i] == 0:
                k = int(k_counts[i])
                # One D2H copy of the K-frame slice rather than K per-frame syncs.
                sliced = batch[i, :k].cpu().numpy()
                out.append(list(sliced))
            else:
                out.append([batch[i, -1].cpu().numpy()])
        return out

    def get_system_prompt(self) -> str:
        """Format system prompt with task-specific values."""
        return super().get_system_prompt().format(step=self.env.cfg.move_step)

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Turn-0 → demo presentation; turn ≥ 1 → executed-actions feedback."""
        step = self.env.episode_length_buf[env_idx].item()
        L_demo = int(self.env._L_demo[env_idx].item())
        if step == 0:
            labels = self.env._demo_labels[env_idx]
            frame_lines = [
                f"Frame {k + 1} ({lbl}):\n  {IMAGE_PLACEHOLDER}"
                for k, lbl in enumerate(labels)
            ]
            return (
                f"DEMO (suboptimal, length {L_demo} steps):\n\n"
                + "\n".join(frame_lines)
                + "\n\nYou are now at the Start state (your current view = "
                "Frame 1). Find a shorter path to the Goal cell."
            )

        rejected = info.get("action_failed")
        blocked = rejected is not None and bool(rejected[env_idx].item())
        walked_t = info.get("extras", {}).get("walked_cells")
        walked_this_turn = int(walked_t[env_idx].item()) if walked_t is not None else 0

        executed, failed_clause = format_executed(
            self._last_sequence[env_idx], walked_this_turn, blocked,
        )
        step_count = int(self.env._step_count[env_idx].item())
        return (
            f"This turn executed: {executed}{failed_clause}. "
            f"Steps so far: {step_count} / demo length {L_demo}.\n\n"
            f"CURRENT view: {IMAGE_PLACEHOLDER}"
        )

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Concise grammar reminder; current view appended via base fallback."""
        return (
            "Unparseable. Valid: move_forward [N], turn_left, turn_right, "
            f"turn_back. Combine ≤ {K_MAX} actions with commas, e.g. "
            f'"move_forward 3, turn_left". CURRENT view: {IMAGE_PLACEHOLDER}'
        )

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        """Sample a 1- to 5-action sequence, biased toward short chains.

        Smoke coverage: occasional 4–5 token chains exercise the deeper
        columns of ``step_states``' loop without burning the step budget
        too fast.
        """
        actions: list[str] = []
        n = rng.choices([1, 2, 3, 4, 5], weights=[0.5, 0.2, 0.1, 0.1, 0.1])[0]
        for _ in range(n):
            a = rng.choice(self.cfg.action_set)
            if a == "move_forward":
                mult = rng.choice([1, 2, 3])
                actions.append(a if mult == 1 else f"{a} {mult}")
            else:
                actions.append(a)
        return ", ".join(actions)
