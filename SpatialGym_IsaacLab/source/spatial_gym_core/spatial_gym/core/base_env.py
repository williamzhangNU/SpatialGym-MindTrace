"""BaseSpatialEnv — abstract base for all SpatialGym environments."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import torch
from collections.abc import Sequence

from isaaclab.envs import DirectRLEnv
from isaaclab.sensors.camera import TiledCamera

from .dynamics.base import StateNode
from .metrics import BaseTaskMetrics

if TYPE_CHECKING:
    from .base_env_cfg import BaseSpatialEnvCfg
    from .vlm_env import BaseVLMEnv


class BaseSpatialEnv(DirectRLEnv):
    """Base environment for SpatialGym tasks (Direct workflow).

    Manages K×B parallel grouping and provides the wrapper factory hook.

    Lifecycle model: each ``env.step()`` calls ``_pre_physics_step`` which runs
    ``clone actions → step_states(actions) → _step_info merge → commit_states()
    → _render_warmup``. For kinematic tasks (all current tasks), ``step_states``
    mutates batched state buffers and ``commit_states`` flushes them to sim.
    Physics tasks (future) would write control inputs in ``step_states`` and
    override ``_post_physics_step`` to pull sim-evolved truths back into
    buffers — the lifecycle skeleton stays the same.

    Action convention: :class:`BaseMultiTurnVLMEnv` reserves tensor action index ``0``
    for ``NOOP`` (the ``null_action`` filler for finished envs and the
    parse-failure fallback). Extras columns are zero-filled for noop rows.
    Subclass ``step_states`` must therefore leave env state unchanged
    when ``actions[:, 0] == 0`` — this typically happens for free via
    conditional dispatch on ``ACT_IDX[name]`` (all ``!= 0``) or lookup tables
    whose row 0 is a zero-effect dummy. Use ``make_act_idx(ACTIONS)`` from
    ``spatial_gym.core`` to build the index map without manually offsetting.

    Subclasses must implement:
        create_vlm_env() -> BaseVLMEnv: factory returning task-specific VLM env.
        _setup_scene(): create scene assets (use InteractiveSceneCfg pattern).
        step_states(actions) -> dict | None: batched per-env state transition.
        get_states / set_states / commit_states: state I/O (lifecycle + dynamics).
        _get_observations() -> dict: return {"policy": tensor, "image": tensor(N,H,W,3)}.
        _get_rewards() -> Tensor: compute per-env rewards.
        _get_dones() -> (terminated, truncated): episode termination logic.
        _reset_idx(env_ids): reset specified envs by variation_id.
    """

    cfg: BaseSpatialEnvCfg

    def __init__(self, cfg: BaseSpatialEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        # Re-derive num_envs from K×B — needed because Hydra overrides
        cfg.scene.num_envs = cfg.num_variations * cfg.num_repeats
        # Sync camera resolution from cfg to scene (all tasks use this)
        if hasattr(cfg.scene, "camera"):
            cfg.scene.camera.width = cfg.camera_width
            cfg.scene.camera.height = cfg.camera_height
        super().__init__(cfg, render_mode, **kwargs)
        # Variation assignment: env_id // B
        num_envs = cfg.num_variations * cfg.num_repeats
        self._variation_ids = torch.arange(num_envs, device=self.device) // cfg.num_repeats

        # Channel for subclasses to pass per-step info from hooks (e.g. _get_dones)
        # into the info dict returned by step(). Reserved keys:
        #   "success"       Tensor[bool]              — per-env episode success
        #   "action_failed" Tensor[bool]              — per-env illegal-action flag
        #   "extras"        dict[str, Tensor[float]]  — task-specific per-env scalars
        #                   recorded verbatim into each turn's trajectory dict so
        #                   metrics can read them via traj[-1].get(key)
        self._step_info: dict[str, Any] = {}

        # TiledCamera doesn't auto-sync Fabric writes back to USD.
        for sensor in self.scene._sensors.values():
            if isinstance(sensor, TiledCamera):
                sensor._view._sync_usd_on_fabric_write = True

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step with ``_step_info`` merge.

        Tasks with an "illegal action" concept set
        ``_step_info["action_failed"]: Tensor[bool]`` per env so downstream
        consumers (e.g. the VLM env's prompt) can react. The rendered image
        is NOT substituted, agents see the current view and the task's
        text prompt tells them the action failed.
        """
        self._step_info = {}
        obs, rew, terminated, truncated, info = super().step(action)
        info.update(self._step_info)
        info.setdefault("success", terminated)
        return obs, rew, terminated, truncated, info

    def _render_warmup(self) -> None:
        """Extra render steps for RTX path tracing convergence after pose changes."""
        for _ in range(self.cfg.num_render_warmup):
            self.sim.render()
            self.scene.update(self.physics_dt)

    def _sync_and_render(self) -> None:
        """Flush scene changes to sim, step physics once, and render to convergence.

        Common sequence after writing poses or changing visibility in ``_reset_idx``.
        """
        self.scene.write_data_to_sim()
        self.sim.step(render=True)
        self.scene.update(self.physics_dt)
        self._render_warmup()

    @property
    def variation_ids(self) -> torch.Tensor:
        """Per-env variation index (shape: [num_envs])."""
        return self._variation_ids

    def create_metrics(self) -> BaseTaskMetrics:
        """Factory: return task-specific metrics calculator. Override for custom metrics."""
        return BaseTaskMetrics()

    def episode_info(self) -> dict:
        """Per-env privileged info for metrics (e.g. shortest path).

        Called by the orchestrator after reset, before the first step.
        Override in subclasses to provide task-specific ground truth.

        Returns:
            Dict mapping info keys to per-env lists (length = num_envs).
        """
        return {}

    # -- State I/O for the dynamics module (opt-in; override only when this
    # task is plugged into a BaseDynamicsEnv wrapper) --

    def _to_env_ids(self, env_ids: Sequence[int] | None) -> torch.Tensor:
        """``env_ids`` as a long tensor on ``self.device``; ``None`` = all envs."""
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _as_tensor(self, x: Any, dtype: torch.dtype = torch.long) -> torch.Tensor:
        """``x`` as a tensor on ``self.device`` with given dtype (default long)."""
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    def get_states(self, env_ids: Sequence[int] | None = None) -> list[StateNode]:
        """Read per-env current states. Override when opting in to dynamics."""
        raise NotImplementedError

    def set_states(
        self, states: Sequence[StateNode], env_ids: Sequence[int] | None = None,
    ) -> None:
        """Write states to internal buffer (no sim flush). Override when opting in."""
        raise NotImplementedError

    def commit_states(self, env_ids: Sequence[int] | None = None) -> None:
        """Flush buffered states to sim for the given envs. Override when opting in."""
        raise NotImplementedError

    # -- VLM env factory (subclass must override) --

    def create_vlm_env(self) -> BaseVLMEnv:
        """Factory: return task-specific VLM env bound to this env.

        Raises:
            NotImplementedError: Subclasses must override.
        """
        raise NotImplementedError

    # -- DirectRLEnv hooks (subclass must implement) --

    def _setup_scene(self) -> None:
        """Set up the scene after InteractiveScene creation.

        For config-based scenes, ``InteractiveScene.__init__`` already handles
        cloning and collision filtering. Only call ``clone_environments`` here
        when ``replicate_physics=True`` (homogeneous envs that need physics
        replication) — heterogeneous scenes (``replicate_physics=False``) are
        fully handled during ``InteractiveScene.__init__``.

        Override for task-specific late-spawning, then call ``super()``.
        """
        if self.cfg.scene.replicate_physics:
            self.scene.clone_environments(copy_from_source=False)
            self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Default lifecycle (see class docstring for the model). Subclasses
        override :meth:`step_states`; override this method only when extra
        non-state bookkeeping outside ``step_states`` is required.
        """
        self.actions = actions.clone()
        info = self.step_states(actions)
        if info:
            self._step_info.update(info)
        self.commit_states()
        self._render_warmup()

    def step_states(self, actions: torch.Tensor) -> dict | None:
        """Batched per-env state transition driven by ``actions`` — task override.

        Use vectorized tensor ops over internal batched buffers (no Python
        per-env loop). Latched flags (e.g. ``_done_requested``) belong here
        too — they're part of action handling. Return per-env info merged
        into ``self._step_info`` (e.g. ``{"action_failed": Tensor[bool]}``)
        or ``None``.
        """
        raise NotImplementedError

    def _apply_action(self) -> None:
        pass  # default no-op; override if needed

    def _get_observations(self) -> dict:
        """Default: single RGB image per env from the scene camera.

        Returns ``{"policy": zeros(N,1), "image": (N,1,H,W,3)}``.
        Override to provide additional images (e.g. goal image).
        """
        camera_rgb = self.scene["camera"].data.output["rgb"][..., :3]  # (N, H, W, 3)
        obs = torch.zeros(self.num_envs, 1, device=self.device)
        return {"policy": obs, "image": camera_rgb.unsqueeze(1)}

    def _get_rewards(self) -> torch.Tensor:
        raise NotImplementedError

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
