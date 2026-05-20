"""``SpatialGymVecEnv`` — ``BaseVLMEnv`` + GRPO accessors (``num_repeats`` / ``num_variations`` / ``variation_id``)."""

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
    """``BaseVLMEnv`` + GRPO geometry accessors. No game logic, no extra state."""

    def __init__(self, vlm_env: BaseVLMEnv) -> None:
        self.vlm_env = vlm_env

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
        return self.vlm_env.active_mask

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
        return self.vlm_env.reset()

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        return self.vlm_env.step(text_actions)


def make_vlm_env(task_id: str, env_cfg: BaseSpatialEnvCfg) -> BaseVLMEnv:
    """Build a task's ``BaseVLMEnv`` from a fully-resolved ``EnvCfg``.

    Must be called AFTER ``AppLauncher`` has launched Isaac Sim. Field-level
    overrides are the caller's responsibility — typically handled by
    :func:`spatial_gym.train.hydra_decorator.resolve_env_cfg`.
    """
    return gym.make(task_id, cfg=env_cfg).unwrapped.create_vlm_env()
