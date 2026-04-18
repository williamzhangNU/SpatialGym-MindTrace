"""Perspective Taking task (T3) -- gym registration."""

import gymnasium as gym

from .perspective_taking_env_cfg import PerspectiveTakingEnvCfg

gym.register(
    id="SpatialGym-PerspectiveTaking-v0",
    entry_point=f"{__name__}.perspective_taking_env:PerspectiveTakingEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perspective_taking_env_cfg:PerspectiveTakingEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
