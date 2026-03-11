"""Novel Path Discovery task — gym registration."""

import gymnasium as gym

from .cfg import NovelPathDiscoveryEnvCfg

gym.register(
    id="SpatialGym-NovelPathDiscovery-v0",
    entry_point=f"{__name__}.env:NovelPathDiscoveryEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.cfg:NovelPathDiscoveryEnvCfg"},
)
