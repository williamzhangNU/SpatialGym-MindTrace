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
# Reuses the same Env class (env / env_cfg files unchanged); the dynamics
# wrapper script consumes the dyn / vlm entry-point kwargs to assemble the stack.
gym.register(
    id="SpatialGym-MentalRotation-FD-MC-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "task_graph_entry_point": f"{__name__}.mental_rotation_graph:MentalRotationGraph",
        "dyn_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCCfg",
        "dyn_env_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCEnv",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnvCfg",
        "vlm_env_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnv",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)

# Inverse-Dynamics + Multiple-Choice (ID-MC) evaluation mode.
gym.register(
    id="SpatialGym-MentalRotation-ID-MC-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "task_graph_entry_point": f"{__name__}.mental_rotation_graph:MentalRotationGraph",
        "dyn_cfg_entry_point": "spatial_gym.core.dynamics:InverseDynamicsMCCfg",
        "dyn_env_entry_point": "spatial_gym.core.dynamics:InverseDynamicsMCEnv",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnvCfg",
        "vlm_env_entry_point": "spatial_gym.core.dynamics:VLMInverseDynamicsMCEnv",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
