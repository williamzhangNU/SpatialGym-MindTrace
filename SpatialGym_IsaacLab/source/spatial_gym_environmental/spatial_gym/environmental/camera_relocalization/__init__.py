"""Camera Relocalization task — gym registration."""

import gymnasium as gym

from .camera_relocalization_env_cfg import CameraRelocEnvCfg  # noqa: F401

gym.register(
    id="SpatialGym-CameraReloc-v0",
    entry_point=f"{__name__}.camera_relocalization_env:CameraRelocEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.camera_relocalization_env_cfg:CameraRelocEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
