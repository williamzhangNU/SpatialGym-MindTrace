"""Novel Path Discovery task — gym registration."""

import gymnasium as gym

from .novel_path_discovery_env_cfg import NovelPathDiscoveryEnvCfg  # noqa: F401

gym.register(
    id="SpatialGym-NovelPathDiscovery-v0",
    entry_point=f"{__name__}.novel_path_discovery_env:NovelPathDiscoveryEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.novel_path_discovery_env_cfg:NovelPathDiscoveryEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
