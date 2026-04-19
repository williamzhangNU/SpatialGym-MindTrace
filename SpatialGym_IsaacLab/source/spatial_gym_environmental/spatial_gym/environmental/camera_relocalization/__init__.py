"""Camera Relocalization task — gym registration."""

import gymnasium as gym

from .camera_relocalization_env_cfg import CameraRelocalizationEnvCfg  # noqa: F401

gym.register(
    id="SpatialGym-CameraRelocalization-v0",
    entry_point=f"{__name__}.camera_relocalization_env:CameraRelocalizationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.camera_relocalization_env_cfg:CameraRelocalizationEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
