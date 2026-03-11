"""Mental Rotation task — gym registration."""

import gymnasium as gym

from .cfg import MentalRotationEnvCfg

gym.register(
    id="SpatialGym-MentalRotation-v0",
    entry_point=f"{__name__}.env:MentalRotationEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.cfg:MentalRotationEnvCfg"},
)
