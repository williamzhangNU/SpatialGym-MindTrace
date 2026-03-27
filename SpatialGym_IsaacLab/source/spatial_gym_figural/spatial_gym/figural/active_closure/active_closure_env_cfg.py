"""ActiveClosure task — SceneCfg, EnvCfg, and VLMEnvCfg for voxel object identification."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.figural.studio_scene import StudioBoothSceneCfg

from .constants import OBJECT_CENTER


@configclass
class ActiveClosureSceneCfg(StudioBoothSceneCfg):
    """Active Closure scene — studio booth with static voxel object (no axis bars)."""

    # Static voxel object (no rigid body — visibility only)
    target_object: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.CuboidCfg(size=(0.5, 0.5, 0.5)),  # placeholder; overridden by manifest
        init_state=AssetBaseCfg.InitialStateCfg(pos=OBJECT_CENTER),
    )


@configclass
class ActiveClosureEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Active Closure environment."""

    action_space = 2   # (action_index, argument)
    observation_space = 1
    state_space = 0

    scene: ActiveClosureSceneCfg = ActiveClosureSceneCfg(
        num_envs=1, env_spacing=6.0, replicate_physics=False,
    )

    # Task settings
    removal_rate: float = 0.5       # fraction of voxels hidden at reset
    reveal_fraction: float = 0.1    # fraction of total voxels revealed per reveal action
    camera_distance: float = 3.5    # viewpoint distance from object center
    max_episode_steps: int = 15
    difficulty: int = 1             # 1=easy, 2=medium, 3=hard

    viewer: ViewerCfg = ViewerCfg(
        eye=(3.5, 0.0, 0.5),
        lookat=OBJECT_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        """Active Closure task-specific settings for logging."""
        return {
            "removal_rate": self.removal_rate,
            "reveal_fraction": self.reveal_fraction,
            "camera_distance": self.camera_distance,
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class ActiveClosureVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Active Closure task."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "view", "reveal", "submit"]
    )
    system_prompt_template: str = (
        "A voxelized 3D object is shown with some cubes hidden.\n"
        "Identify its category from the options provided.\n\n"
        "Actions:\n"
        "  view <N> — switch to viewpoint N (1-6)\n"
        "  reveal — show more hidden cubes\n"
        "  submit <LETTER> — submit answer (e.g. 'submit A')\n\n"
        "Reply with exactly one action."
    )
