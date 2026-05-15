"""Mental Rotation task — gym registration."""

import gymnasium as gym

from .mental_rotation_env_cfg import MentalRotationEnvCfg

gym.register(
    id="SpatialGym-MentalRotation-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)

# Forward-Dynamics + Multiple-Choice (FD-MC) evaluation mode.
# Reuses the same Env class (env / env_cfg files unchanged); the FD-MC wrapper
# script consumes the extra *_entry_point kwargs to assemble the wrapper stack.
gym.register(
    id="SpatialGym-MentalRotation-FD-MC-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "task_graph_entry_point": f"{__name__}.mental_rotation_graph:MentalRotationGraph",
        "fd_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCCfg",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
