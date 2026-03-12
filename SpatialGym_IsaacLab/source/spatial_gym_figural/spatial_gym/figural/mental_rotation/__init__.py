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
