"""BaseSpatialEnvCfg — base config for all SpatialGym environments."""

from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


@configclass
class BaseSpatialEnvCfg(DirectRLEnvCfg):
    """Base configuration shared by all SpatialGym environments.

    Extends DirectRLEnvCfg with K×B parallelism and camera settings.
    """

    # K×B parallelism
    num_variations: int = 1  # K: number of distinct scene configurations
    num_repeats: int = 1  # B: repeats per variation

    # Camera rendering (used by wrapper, not env internals)
    camera_width: int = 256
    camera_height: int = 256

    # Episode limits
    max_episode_steps: int = 10

    # Debug
    debug_viz: bool = False

    # Simulation defaults
    decimation = 1
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, render_interval=1)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=4.0, replicate_physics=True)

    def __post_init__(self) -> None:
        """Derive num_envs from K × B, and episode_length_s from max_episode_steps."""
        self.scene.num_envs = self.num_variations * self.num_repeats
        # Derive episode_length_s so DirectRLEnv computes max_episode_length correctly
        self.episode_length_s = self.max_episode_steps * self.decimation * self.sim.dt
        super().__post_init__()
