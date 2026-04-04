"""Perspective Taking (T3) -- SceneCfg, EnvCfg, and VLMEnvCfg.

Agent orbits a camera around a scene of CLEVR objects (loaded from manifest)
and predicts what a virtual avatar sees from its viewpoint by selecting one of
four candidate images.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.figural.studio_scene import CheckerboardSceneCfg

from .constants import CAMERA_DISTANCE, NUM_CANDIDATES, SCENE_CENTER

# Fallback object material (used when no manifest is provided)
_FALLBACK_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.65, metallic=0.0,
)

# Dark walls that blend with the checkerboard background
_BOOTH_HALF = 8.0
_BOOTH_HEIGHT = 10.0
_BOOTH_SIZE = _BOOTH_HALF * 2
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.02, 0.04, 0.10), roughness=0.90, metallic=0.0,
)


@configclass
class PerspectiveTakingSceneCfg(CheckerboardSceneCfg):
    """Checkerboard scene with dark enclosure walls to block neighboring envs.

    Inherits the dark-blue checkerboard ground and directional lighting from
    ``CheckerboardSceneCfg``. Dark walls blend with the background and prevent
    objects from neighboring environments from being visible at low camera
    elevations.
    """

    # Dark enclosure walls — blend with the checkerboard background
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftWall",
        spawn=sim_utils.CuboidCfg(size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    right_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightWall",
        spawn=sim_utils.CuboidCfg(size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=sim_utils.CuboidCfg(size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -_BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )
    front_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FrontWall",
        spawn=sim_utils.CuboidCfg(size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, _BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )

    # CLEVR objects -- fallback is a single cube; manifest overrides with MultiUsdFileCfg
    # Note: kinematic_enabled must be False here (Isaac Sim 5.0 GPU tensor view bug
    # with kinematic + MultiAssetSpawnerCfg). disable_gravity keeps objects stationary.
    target_scene: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_scene",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(size=(0.3, 0.3, 0.3), visual_material=_FALLBACK_MATERIAL),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            random_choice=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=SCENE_CENTER),
    )

    # Avatar marker: orange cone repositioned at each reset
    avatar_marker: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/avatar_marker",
        spawn=sim_utils.ConeCfg(
            radius=0.25,
            height=0.7,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.45, 0.0), roughness=0.5, metallic=0.0,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=SCENE_CENTER),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
        ),
        width=512,
        height=512,
        data_types=["rgb"],
    )


@configclass
class PerspectiveTakingEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Perspective Taking (T3) environment."""

    action_space = 1   # action index
    observation_space = 1
    state_space = 0

    scene: PerspectiveTakingSceneCfg = PerspectiveTakingSceneCfg(
        num_envs=1, env_spacing=20.0, replicate_physics=False,
    )

    max_episode_steps: int = 20
    difficulty: int = 1   # 1=easy (small angle diff), 2=medium, 3=hard

    viewer: ViewerCfg = ViewerCfg(
        eye=(CAMERA_DISTANCE, 0.0, CAMERA_DISTANCE * 0.6),
        lookat=SCENE_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class PerspectiveTakingVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Perspective Taking (T3)."""

    action_set: list[str] = field(
        default_factory=lambda: [
            "noop", "+az", "-az", "+el", "-el",
            "submit_1", "submit_2", "submit_3", "submit_4",
        ]
    )
    system_prompt_template: str = (
        "You are looking at a 3D scene with colored geometric objects.\n"
        "An orange cone marks a virtual avatar's position in the scene.\n\n"
        "Your task: predict which of the 4 candidate images shows what the\n"
        "avatar sees from its position. Orbit the camera to explore the scene\n"
        "and gather information, then submit your answer.\n\n"
        "Camera controls (orbital, 30 deg steps):\n"
        "  +az / -az  -- rotate horizontally (azimuth)\n"
        "  +el / -el  -- tilt vertically (elevation: 15=near-horizon, 75=steep)\n"
        "  noop       -- skip this turn\n\n"
        "Submit:\n"
        "  submit_1 / submit_2 / submit_3 / submit_4\n"
        "  -- pick the candidate that matches the avatar's view\n\n"
        "First turn shows 4 numbered candidate images, then your current view.\n"
        "Later turns show your current view only.\n"
        "Reply with exactly one action."
    )
