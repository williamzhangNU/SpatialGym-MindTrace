"""CLEVR Spatial Reasoning task — gym registration."""

import gymnasium as gym

from .clevr_spatial_env_cfg import CLEVRSpatialEnvCfg

gym.register(
    id="SpatialGym-CLEVRSpatial-v0",
    entry_point=f"{__name__}.clevr_spatial_env:CLEVRSpatialEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.clevr_spatial_env_cfg:CLEVRSpatialEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
