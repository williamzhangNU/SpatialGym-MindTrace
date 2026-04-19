"""Active Closure task — gym registration."""

import gymnasium as gym

from .active_closure_env_cfg import ActiveClosureEnvCfg

gym.register(
    id="SpatialGym-ActiveClosure-v0",
    entry_point=f"{__name__}.active_closure_env:ActiveClosureEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.active_closure_env_cfg:ActiveClosureEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
