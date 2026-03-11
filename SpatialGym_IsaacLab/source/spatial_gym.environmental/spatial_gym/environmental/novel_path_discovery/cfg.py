"""NovelPathDiscovery task — EnvCfg and VLMEnvWrapperCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, WrapperCfg


@configclass
class NovelPathDiscoveryEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Novel Path Discovery environment.

    Task-specific fields extend BaseSpatialEnvCfg.
    Scene assets should be declared as InteractiveSceneCfg fields.
    """

    # Spaces
    action_space = 4  # discrete: forward, back, left, right
    observation_space = 1
    state_space = 0

    # Task-specific
    grid_size: int = 10
    max_episode_steps: int = 50


@dataclass
class NovelPathDiscoveryVLMEnvWrapperCfg(WrapperCfg):
    """VLM env wrapper configuration for Novel Path Discovery task."""

    action_set: list[str] = field(default_factory=lambda: ["forward", "backward", "left", "right"])
    system_prompt_template: str = (
        "You are navigating a grid environment. "
        "Find a novel path to the goal. "
        "Reply with one action: forward, backward, left, or right."
    )
