"""``SpatialGymVecEnv`` — batched VLM env adapter for RL training.

Wraps a ``BaseVLMEnv`` so the rollout collector gets a clean batched env API:
reset / step + an ``active_mask`` that latches done envs + accessors for
``system_prompt`` / ``null_action`` / K-B geometry. Adds no game logic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch

if TYPE_CHECKING:
    # spatial_gym.core pulls Isaac Lab — kept type-only so this file stays
    # importable in the A2 "no Isaac Lab" test environment.
    from spatial_gym.core.base_env_cfg import BaseSpatialEnvCfg
    from spatial_gym.core.vlm_env import BaseVLMEnv


class SpatialGymVecEnv:
    """Batched ``BaseVLMEnv`` with monotone per-env active mask.

    - Inactive env slots in ``step(text_actions)`` are auto-rewritten to
      ``null_action`` (caller-safe: callers can leave any string there).
    - ``active_mask`` only ever transitions ``True → False`` (until ``reset``).
    """

    def __init__(self, vlm_env: BaseVLMEnv) -> None:
        self.vlm_env = vlm_env
        self._active: list[bool] = [True] * vlm_env.num_envs

    # -- accessors --

    @property
    def num_envs(self) -> int:
        return self.vlm_env.num_envs

    @property
    def system_prompt(self) -> str:
        return self.vlm_env.get_system_prompt()

    @property
    def null_action(self) -> str:
        return self.vlm_env.null_action

    @property
    def active_mask(self) -> list[bool]:
        return list(self._active)

    @property
    def task_name(self) -> str:
        return self.vlm_env.task_name

    @property
    def num_repeats(self) -> int:
        """``B`` — rollouts per GRPO group (must match actor.grpo.group_size)."""
        return self.vlm_env.env.cfg.num_repeats

    @property
    def num_variations(self) -> int:
        """``K`` — unique prompts per rollout batch."""
        return self.vlm_env.env.cfg.num_variations

    def variation_id(self, env_idx: int) -> int:
        """GRPO group id = ``env_idx // num_repeats``."""
        return env_idx // self.num_repeats

    # -- lifecycle --

    def reset(self) -> tuple[dict, dict]:
        """Reset all envs; init ``active_mask`` from ``info.get("valid", ...)``."""
        obs, info = self.vlm_env.reset()
        self._active = list(info.get("valid", [True] * self.num_envs))
        return obs, info

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Batched step. Inactive envs forced to ``null_action`` first.

        After return, ``active_mask[i]`` is False for every env that just
        terminated or truncated.
        """
        assert len(text_actions) == self.num_envs, (
            f"Expected {self.num_envs} actions, got {len(text_actions)}"
        )
        null = self.null_action
        sanitised = [a if self._active[i] else null for i, a in enumerate(text_actions)]
        obs, rewards, terminated, truncated, info = self.vlm_env.step(sanitised)

        # Latch deactivation: was active AND (terminated OR truncated).
        done = (terminated | truncated).tolist()
        self._active = [a and not d for a, d in zip(self._active, done)]
        return obs, rewards, terminated, truncated, info


def make_vlm_env(task_id: str, env_cfg: BaseSpatialEnvCfg) -> BaseVLMEnv:
    """Build a task's ``BaseVLMEnv`` from a fully-resolved ``EnvCfg``.

    Must be called AFTER ``AppLauncher`` has launched Isaac Sim. Field-level
    overrides are the caller's responsibility — typically handled by
    :func:`spatial_gym.train.hydra_decorator.resolve_env_cfg`.
    """
    return gym.make(task_id, cfg=env_cfg).unwrapped.create_vlm_env()
