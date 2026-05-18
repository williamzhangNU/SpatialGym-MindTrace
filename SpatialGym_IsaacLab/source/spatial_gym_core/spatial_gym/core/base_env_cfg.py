"""BaseSpatialEnvCfg — base config for all SpatialGym environments."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass


@configclass
class BaseSpatialSceneCfg(InteractiveSceneCfg):
    """Base scene with ground plane and dome light.

    Task-specific scene configs should inherit this and add their own assets.
    """

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class BaseSpatialEnvCfg(DirectRLEnvCfg):
    """Base configuration shared by all SpatialGym environments.

    Extends DirectRLEnvCfg with K×B parallelism and camera settings.
    """

    # K×B parallelism
    num_variations: int = 1  # K: number of distinct scene configurations
    num_repeats: int = 1  # B: repeats per variation

    # Camera rendering (used by both env and VLM wrapper)
    camera_width: int = 512
    camera_height: int = 512

    # Episode limits
    max_episode_steps: int = 10

    # Reproducibility
    seed: int = 1024

    # Assets — manifest JSON path (absolute or relative to CWD; empty = use default shapes)
    manifest: str = ""

    # Extra render steps for in-reset image captures (RTX quality mode needs
    # more frames than the default to converge).
    num_render_warmup: int = 8

    # Debug
    debug_viz: bool = False

    # Simulation defaults — kinematics only (no physics integration).
    # RTX renderer: quality mode + DLAA anti-aliasing for all SpatialGym tasks.
    decimation = 1
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.1, render_interval=1, gravity=(0.0, 0.0, 0.0),
        render=sim_utils.RenderCfg(rendering_mode="quality", antialiasing_mode="DLAA"),
    )
    scene: BaseSpatialSceneCfg = BaseSpatialSceneCfg(num_envs=1, env_spacing=4.0, replicate_physics=True)

    # Viewport camera (debug): tasks override eye/lookat
    viewer: ViewerCfg = ViewerCfg(
        eye=(3.0, -3.0, 3.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        """Task-specific settings for logging. Override in subclasses."""
        return {}

    def env_settings(self) -> dict:
        """Env-level reproducibility settings for run-metadata logging.

        Kept separate from :meth:`task_settings` so task subclasses don't need
        ``super()`` discipline. Add base-cfg fields here as they become
        relevant to reproducing a run.
        """
        return {
            "seed": self.seed,
            "num_variations": self.num_variations,
            "num_repeats": self.num_repeats,
            "max_episode_steps": self.max_episode_steps,
            "manifest": self.manifest,
        }

    def __post_init__(self) -> None:
        """Derive num_envs from K × B, and episode_length_s from max_episode_steps."""
        self.scene.num_envs = self.num_variations * self.num_repeats
        # Derive episode_length_s so DirectRLEnv computes max_episode_length correctly
        self.episode_length_s = self.max_episode_steps * self.decimation * self.sim.dt
        super().__post_init__()
