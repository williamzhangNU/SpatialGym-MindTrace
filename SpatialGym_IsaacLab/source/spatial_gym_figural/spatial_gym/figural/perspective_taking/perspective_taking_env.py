"""Perspective Taking (T3) -- Env and VLM Env.

Agent orbits a camera around a scene and finds the viewpoint that matches a
pre-rendered target image. Camera state lives on a discrete ``(az_idx, el_idx)``
grid — az wraps, el is bounded.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import numpy as np
import torch

from spatial_gym.core import BaseMultiTurnVLMEnv, BaseSpatialEnv
from spatial_gym.core.assets import select_and_flatten_assets
from spatial_gym.core.utils import make_per_env_torch_generators, set_camera_view_from_env
from spatial_gym.core.utils.answer_tag import extract_answer_tag
from spatial_gym.core.vlm_env import IMAGE_PLACEHOLDER

from .constants import (
    ACT_IDX,
    ACTION_RE,
    CAMERA_DISTANCE,
    DIFFICULTY_RANGES,
    MAX_ELEVATION_DEG,
    MIN_EL_OFFSET_DEG,
    SCENE_CENTER,
    PerspectiveState,
)
from .perspective_taking_env_cfg import (
    PerspectiveTakingEnvCfg,
    PerspectiveTakingVLMEnvCfg,
)
from .perspective_taking_metrics import PerspectiveTakingMetrics


class PerspectiveTakingEnv(BaseSpatialEnv):
    """Perspective Taking environment (T3).

    Each episode picks a random target viewpoint on the discrete ``(az, el)``
    grid, renders a goal image from it, then lets the agent orbit the camera
    to find the matching cell and issue ``done``.
    """

    cfg: PerspectiveTakingEnvCfg

    def __init__(self, cfg: PerspectiveTakingEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        step_deg = float(cfg.step_deg)
        assert step_deg > 0.0 and abs(360.0 % step_deg) < 1e-6, (
            f"step_deg={step_deg} must be positive and divide 360°"
        )
        assert abs(MAX_ELEVATION_DEG % step_deg) < 1e-6, (
            f"step_deg={step_deg} must divide MAX_ELEVATION_DEG={MAX_ELEVATION_DEG}°"
        )
        assert 0.0 < MIN_EL_OFFSET_DEG < step_deg, (
            f"MIN_EL_OFFSET_DEG={MIN_EL_OFFSET_DEG} must lie in (0, step_deg={step_deg})"
        )
        # Agent-visible el grid: {0°, step, 2·step, ..., MAX_ELEVATION_DEG} — endpoints included.
        self._num_az_steps = int(round(360.0 / step_deg))
        self._num_el_steps = int(round(MAX_ELEVATION_DEG / step_deg)) + 1

        self._entries_per_env: list = []
        if cfg.manifest:
            self._entries_per_env, usd_paths = select_and_flatten_assets(
                cfg.manifest, cfg.num_variations, cfg.num_repeats, cfg.seed,
                filter_fn=lambda e: e.meta.get("difficulty") == cfg.difficulty,
            )
            cfg.scene.target_scene.spawn = sim_utils.MultiUsdFileCfg(
                usd_path=usd_paths,
                random_choice=False,
            )

        super().__init__(cfg, render_mode, **kwargs)

        n = self.num_envs

        # STATE: per-env agent (az, el) on the spherical grid.
        self._agent_az_idx = torch.zeros(n, device=self.device, dtype=torch.long)
        self._agent_el_idx = torch.zeros(n, device=self.device, dtype=torch.long)
        # Episode constants set in _reset_idx (only used for goal image + success check).
        self._target_az_idx = torch.zeros(n, device=self.device, dtype=torch.long)
        self._target_el_idx = torch.zeros(n, device=self.device, dtype=torch.long)
        self._initial_agent_az_idx = torch.zeros(n, device=self.device, dtype=torch.long)
        self._initial_agent_el_idx = torch.zeros(n, device=self.device, dtype=torch.long)

        # Goal image captured at reset (N, H, W, 3) uint8
        self._goal_images = torch.zeros(
            n, cfg.camera_height, cfg.camera_width, 3,
            device=self.device, dtype=torch.uint8,
        )

        # Done-submission flag
        self._done_requested = torch.zeros(n, device=self.device, dtype=torch.bool)

        self._scene_center = torch.tensor(SCENE_CENTER, device=self.device, dtype=torch.float32)

        # Precompute the (A, E, 3) sphere offset table — one entry per grid cell.
        # Real rendered el = agent-visible el (idx * step_deg), except idx=0 which
        # uses MIN_EL_OFFSET_DEG so the camera stays above the floor.
        az_rad = torch.deg2rad(
            torch.arange(self._num_az_steps, device=self.device, dtype=torch.float32) * step_deg
        )
        el_real = torch.arange(self._num_el_steps, device=self.device, dtype=torch.float32) * step_deg
        el_real[0] = MIN_EL_OFFSET_DEG
        el_rad = torch.deg2rad(el_real)
        az_g, el_g = torch.meshgrid(az_rad, el_rad, indexing="ij")
        self._offset_table = CAMERA_DISTANCE * torch.stack([
            torch.cos(az_g) * torch.cos(el_g),
            torch.sin(az_g) * torch.cos(el_g),
            torch.sin(el_g),
        ], dim=-1)

        # Per-env pose RNGs — repeats of the same variation share the same seed
        self._pose_gens = make_per_env_torch_generators(self, "pt")

    # -- Factories --

    def create_vlm_env(self) -> PerspectiveTakingVLMEnv:
        return PerspectiveTakingVLMEnv(self, PerspectiveTakingVLMEnvCfg())

    def create_metrics(self) -> PerspectiveTakingMetrics:
        return PerspectiveTakingMetrics()

    # -- Step hooks --

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Apply ``(direction, multiplier)``: az wraps; el out-of-range → ``action_failed``."""
        dir_idx = actions[:, 0].long()
        mult = actions[:, 1].long()

        is_az = dir_idx == ACT_IDX["az"]
        is_el = dir_idx == ACT_IDX["el"]
        is_done = dir_idx == ACT_IDX["done"]

        self._agent_az_idx = (self._agent_az_idx + is_az * mult) % self._num_az_steps
        new_el = self._agent_el_idx + is_el * mult
        valid = (new_el >= 0) & (new_el < self._num_el_steps)
        self._agent_el_idx = torch.where(valid, new_el, self._agent_el_idx)

        self._done_requested = self._done_requested | is_done

        return {"action_failed": is_el & ~valid}

    def _get_observations(self) -> dict:
        """Always return goal + current images: ``(N, 2, H, W, 3)``."""
        obs = super()._get_observations()
        goal = self._goal_images.unsqueeze(1)
        obs["image"] = torch.cat([goal, obs["image"]], dim=1)
        return obs

    def _viewpoint_match(self) -> torch.Tensor:
        """Exact grid-cell equality (integer indices)."""
        return (
            (self._agent_az_idx == self._target_az_idx)
            & (self._agent_el_idx == self._target_el_idx)
        )

    def _get_rewards(self) -> torch.Tensor:
        """Placeholder reward (0)."""
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = self._done_requested.clone()
        truncated = self.episode_length_buf >= self.max_episode_length
        self._step_info["success"] = self._done_requested & self._viewpoint_match()
        return terminated, truncated

    # -- Reset --

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        """Render-twice reset: capture goal at target pose, then move to agent start."""
        super()._reset_idx(env_ids)
        env_ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        if not env_ids:
            return

        env_ids_t = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        t_az, t_el, a_az, a_el = self._sample_reset_poses(env_ids)

        self._target_az_idx[env_ids_t] = t_az
        self._target_el_idx[env_ids_t] = t_el
        self._initial_agent_az_idx[env_ids_t] = a_az
        self._initial_agent_el_idx[env_ids_t] = a_el
        self._done_requested[env_ids_t] = False

        # Pass 1: capture goal image at target pose.
        self._render_at_pose(env_ids_t, t_az, t_el)
        rgb = self.scene["camera"].data.output["rgb"][..., :3]
        self._goal_images[env_ids_t] = rgb[env_ids_t]

        # Pass 2: agent start pose for the first observation.
        self._render_at_pose(env_ids_t, a_az, a_el)

    # -- Helpers --

    def _sample_reset_poses(
        self, env_ids: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``(target_az, target_el, init_az, init_el)`` per env.

        Az wraps so any sign works. El is bounded: a random sign is tried
        first, flipped if the proposed cell would leave ``[0, num_el_steps)``,
        then clamped as a safety net.
        """
        az_min, az_max, el_min, el_max = DIFFICULTY_RANGES[self.cfg.difficulty]
        t_az = self._sample_ints(env_ids, 0, self._num_az_steps)
        t_el = self._sample_ints(env_ids, 0, self._num_el_steps)

        # Az wraps modulo, so the offset is used once.
        m_az = self._sample_ints(env_ids, az_min, az_max + 1)
        s_az = self._rand_sign(env_ids)
        a_az = (t_az + m_az * s_az) % self._num_az_steps

        # El is bounded; (m_el, s_el) are retained so the flip fallback can reuse them.
        m_el = self._sample_ints(env_ids, el_min, el_max + 1)
        s_el = self._rand_sign(env_ids)
        proposed = t_el + m_el * s_el
        out = (proposed < 0) | (proposed >= self._num_el_steps)
        a_el = torch.where(out, t_el - m_el * s_el, proposed).clamp(
            0, self._num_el_steps - 1,
        )
        return t_az, t_el, a_az, a_el

    def _render_at_pose(
        self, env_ids_t: torch.Tensor, az: torch.Tensor, el: torch.Tensor,
    ) -> None:
        """Set ``(az, el)`` for ``env_ids_t``, commit cameras, render warmup."""
        self._agent_az_idx[env_ids_t] = az
        self._agent_el_idx[env_ids_t] = el
        self.commit_states(env_ids_t)
        self._render_warmup()

    def _sample_ints(self, env_ids: list[int], low: int, high: int) -> torch.Tensor:
        """One int per env from that env's generator; returns ``(len(env_ids),)`` long tensor."""
        return torch.tensor(
            [
                int(torch.randint(
                    low, high, (1,), device=self.device, generator=self._pose_gens[i],
                ).item())
                for i in env_ids
            ],
            device=self.device, dtype=torch.long,
        )

    def _rand_sign(self, env_ids: list[int]) -> torch.Tensor:
        """Uniform ±1 per env (generator-scoped)."""
        return self._sample_ints(env_ids, 0, 2) * 2 - 1

    def _update_camera_poses(self) -> None:
        """Push all cameras to their current ``(az_idx, el_idx)`` via the cached offset table."""
        offset = self._offset_table[self._agent_az_idx, self._agent_el_idx]  # (N, 3)
        set_camera_view_from_env(
            self.scene["camera"], self.scene.env_origins,
            eye_local=self._scene_center + offset,
            target_local=self._scene_center,
        )

    # -- Info --

    def episode_info(self) -> dict:
        """Per-env privileged info (agent-visible degrees + Manhattan shortest path)."""
        step = self.cfg.step_deg
        return {
            "target_az_deg": (self._target_az_idx.float() * step).tolist(),
            "target_el_deg": (self._target_el_idx.float() * step).tolist(),
            "initial_agent_az_deg": (self._initial_agent_az_idx.float() * step).tolist(),
            "initial_agent_el_deg": (self._initial_agent_el_idx.float() * step).tolist(),
            "shortest_steps": self._shortest_steps().tolist(),
        }

    def _shortest_steps(self) -> torch.Tensor:
        """Minimum unit-step cost: Manhattan on cyclic-az × bounded-el + 1 done."""
        d_az = (self._initial_agent_az_idx - self._target_az_idx).abs()
        d_az = torch.minimum(d_az, self._num_az_steps - d_az)
        d_el = (self._initial_agent_el_idx - self._target_el_idx).abs()
        return d_az + d_el + 1

    # -- State I/O --

    @property
    def num_az_steps(self) -> int:
        return self._num_az_steps

    @property
    def num_el_steps(self) -> int:
        return self._num_el_steps

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[PerspectiveState]:
        """Read per-env current ``(az_idx, el_idx)`` as :class:`PerspectiveState`."""
        return PerspectiveState.from_tensors(
            {"agent_az_idx": self._agent_az_idx, "agent_el_idx": self._agent_el_idx},
            self._to_env_ids(env_ids),
        )

    def set_states(
        self, states: Sequence[PerspectiveState], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write ``(az_idx, el_idx)`` into per-env state buffers (no sim flush)."""
        ids = self._to_env_ids(env_ids)
        packed = PerspectiveState.to_tensors(states, self.device)
        self._agent_az_idx[ids] = packed["agent_az_idx"]
        self._agent_el_idx[ids] = packed["agent_el_idx"]

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Push the buffered ``(az_idx, el_idx)`` to the camera poses."""
        del env_ids  # camera-pose update is a single global gather
        self._update_camera_poses()


# ---------------------------------------------------------------------------
# VLM Env
# ---------------------------------------------------------------------------


class PerspectiveTakingVLMEnv(BaseMultiTurnVLMEnv):
    """VLM env for Perspective Taking -- parses ``az/el [N]`` or ``done``."""

    cfg: PerspectiveTakingVLMEnvCfg

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Step 0: ``[goal, current]``; later: ``[current]`` only."""
        all_images = super()._extract_images(obs)
        return [
            imgs if self.env.episode_length_buf[i].item() == 0 else imgs[-1:]
            for i, imgs in enumerate(all_images)
        ]

    def get_system_prompt(self) -> str:
        env: PerspectiveTakingEnv = self.env  # type: ignore[assignment]
        return super().get_system_prompt().format(step_deg=int(env.cfg.step_deg))

    @staticmethod
    def parse_action(text: str, env_idx: int) -> dict:
        """Parse ``az/el [N]`` or ``done``; N is a signed int (default +1).

        Prefers the content of ``<answer>...</answer>``; falls back to scanning
        the full reply so models that omit the tag still work. ``@staticmethod``
        so :class:`PerspectiveTakingGraph` can reuse it without an env instance.
        """
        scope = extract_answer_tag(text) or text
        match = ACTION_RE.search(scope.strip())
        if not match:
            return {"action": None}
        name = match.group(1).lower()
        arg = match.group(2)
        if name == "done":
            return {"action": "done", "extras": [0.0]}
        if name in ("az", "el"):
            multiplier = int(arg) if arg else 1
            return {"action": name, "extras": [float(multiplier)]}
        return {"action": None}

    def format_observation(self, env_idx: int, info: dict) -> str:
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            return (
                f"Target image: {IMAGE_PLACEHOLDER}\n"
                f"Your current view: {IMAGE_PLACEHOLDER}"
            )
        prefix = ""
        rejected = info.get("action_failed")
        if rejected is not None and bool(rejected[env_idx].item()):
            prefix = "(Previous action rejected: elevation out of range — no change applied.) "
        return f"{prefix}Your current view: {IMAGE_PLACEHOLDER}"

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Reminds the agent of the valid grammar."""
        return f"Unparseable. Use az/el <signed N> or done. Current view: {IMAGE_PLACEHOLDER}"

    @staticmethod
    def sample_random_action(env_idx: int, rng: random.Random) -> str:
        """Sample a signed multi-step ``az`` / ``el`` move.

        Excludes ``done`` — random agent baselines exercise the action API but
        should rely on episode-length truncation to terminate, not a coin-flip
        ``done``. Lets a future PT task graph delegate to this sampler directly.
        """
        axis = rng.choice(["az", "el"])
        multiplier = rng.choice([-3, -2, -1, 1, 2, 3])
        return f"{axis} {multiplier}"

