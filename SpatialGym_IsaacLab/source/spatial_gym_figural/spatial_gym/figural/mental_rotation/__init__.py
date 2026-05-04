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

# Forward-Dynamics evaluation mode for Mental Rotation. Reuses the same Env
# class (no env-side changes); the FD wrapper script consumes the extra
# *_entry_point kwargs to assemble the wrapper stack.
gym.register(
    id="SpatialGym-MentalRotation-FD-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "dynamics_entry_point": f"{__name__}.mental_rotation_dynamics:MentalRotationDynamics",
        "fd_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsCfg",
        "vlm_cfg_entry_point": "spatial_gym.core.vlm_dynamics_env:VLMDynamicsEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
