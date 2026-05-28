"""Perspective Taking task (T3) -- gym registration."""

import gymnasium as gym

gym.register(
    id="SpatialGym-PerspectiveTaking-v0",
    entry_point=f"{__name__}.perspective_taking_env:PerspectiveTakingEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perspective_taking_env_cfg:PerspectiveTakingEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)

# Forward-Dynamics + Multiple-Choice (FD-MC) evaluation mode.
gym.register(
    id="SpatialGym-PerspectiveTaking-FD-MC-v0",
    entry_point=f"{__name__}.perspective_taking_env:PerspectiveTakingEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.perspective_taking_env_cfg:PerspectiveTakingEnvCfg",
        "task_graph_entry_point": f"{__name__}.perspective_taking_graph:PerspectiveTakingGraph",
        "dyn_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCCfg",
        "dyn_env_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCEnv",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnvCfg",
        "vlm_env_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnv",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
