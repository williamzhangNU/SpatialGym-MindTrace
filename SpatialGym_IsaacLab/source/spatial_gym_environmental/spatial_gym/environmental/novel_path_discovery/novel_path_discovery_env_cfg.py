"""NovelPathDiscovery task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


@configclass
class NovelPathDiscoverySceneCfg(BaseSpatialSceneCfg):
    """Scene config for Novel Path Discovery — inherits ground + light from base."""

    # TODO: add grid walls, agent, goal with {ENV_REGEX_NS}/... paths
    # TODO: add TiledCamera for VLM observation rendering


@configclass
class NovelPathDiscoveryEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Novel Path Discovery environment."""

    action_space = 1  # single discrete action index (into VLM action_set)
    observation_space = 1
    state_space = 0

    scene: NovelPathDiscoverySceneCfg = NovelPathDiscoverySceneCfg(num_envs=1, env_spacing=4.0)

    grid_size: int = 10
    max_episode_steps: int = 50


@dataclass
class NovelPathDiscoveryVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Novel Path Discovery task."""

    action_set: list[str] = field(default_factory=lambda: ["forward", "backward", "left", "right"])
    system_prompt_template: str = (
        "You are navigating a grid environment. "
        "Find a novel path to the goal. "
        "Reply with one action: forward, backward, left, or right."
    )
