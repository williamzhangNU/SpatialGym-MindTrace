"""Scene Mental Rotation task — gym registration."""

import gymnasium as gym

from .scene_mental_rotation_env_cfg import SceneMentalRotationEnvCfg

gym.register(
    id="SpatialGym-SceneMentalRotation-v0",
    entry_point=f"{__name__}.scene_mental_rotation_env:SceneMentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.scene_mental_rotation_env_cfg:SceneMentalRotationEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
