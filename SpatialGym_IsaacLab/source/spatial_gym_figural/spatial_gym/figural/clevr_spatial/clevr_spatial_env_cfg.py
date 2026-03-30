"""CLEVRSpatial task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg
from spatial_gym.core.utils import look_at_quat

from .constants import CAMERA_EYE, OBJECT_CENTER

# ---------------------------------------------------------------------------
# Scene materials — warm neutral palette for clean renders
# ---------------------------------------------------------------------------

_FLOOR_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.88, 0.87, 0.84), roughness=0.60, metallic=0.0,
)
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.92, 0.91, 0.89), roughness=0.75, metallic=0.0,
)

# Booth geometry
_BOOTH_HALF = 2.5
_BOOTH_HEIGHT = 4.0
_BOOTH_SIZE = _BOOTH_HALF * 2

# 3-point lighting — positioned for clean shadows on tabletop objects
_KEY_POS = (2.0, -2.0, 3.5)
_FILL_POS = (-1.5, 1.5, 3.0)
_RIM_POS = (0.0, 2.5, 3.8)
_KEY_ROT = look_at_quat(_KEY_POS, OBJECT_CENTER)
_FILL_ROT = look_at_quat(_FILL_POS, OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, OBJECT_CENTER)


@configclass
class CLEVRSpatialSceneCfg(BaseSpatialSceneCfg):
    """Bright studio for CLEVR tabletop scenes.

    Light, warm-toned floor and walls with soft 3-point lighting.
    Objects are spawned procedurally at runtime — no static target_object here.
    """

    # Override inherited ground/light
    ground = None
    dome_light = None

    # Ambient fill
    ambient_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=400.0, color=(0.96, 0.96, 1.00)),
    )

    # Per-env floor
    booth_ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), visual_material=_FLOOR_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    # 3 walls (open front for camera)
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    right_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -_BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )

    # 3-point lighting
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/KeyLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=10000.0, color=(1.00, 0.97, 0.93), radius=0.30,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_KEY_POS, rot=_KEY_ROT),
    )
    fill_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FillLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=5000.0, color=(0.93, 0.95, 1.00), radius=0.35,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_FILL_POS, rot=_FILL_ROT),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RimLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=4000.0, color=(0.97, 0.98, 1.00), radius=0.20,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_RIM_POS, rot=_RIM_ROT),
    )

    # Camera — elevated oblique view looking down at tabletop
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
class CLEVRSpatialEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the CLEVR Spatial Reasoning environment."""

    action_space = 1   # answer index
    observation_space = 1
    state_space = 0

    scene: CLEVRSpatialSceneCfg = CLEVRSpatialSceneCfg(
        num_envs=1, env_spacing=8.0, replicate_physics=True,
    )

    # Task settings
    num_objects: int | None = None  # None = random 3–8
    max_episode_steps: int = 1      # single-turn: one question per episode
    difficulty: int = 1             # 1=easy (few objects), 2=medium, 3=hard (many + ambiguous)

    viewer: ViewerCfg = ViewerCfg(
        eye=CAMERA_EYE,
        lookat=OBJECT_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "num_objects": self.num_objects,
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class CLEVRSpatialVLMEnvCfg(VLMEnvCfg):
    """VLM env config for CLEVR Spatial task."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "yes", "no", "submit"]
    )
    system_prompt_template: str = (
        "You see a 3D scene with colored geometric objects on a table.\n"
        "Answer the spatial relationship question about the objects.\n\n"
        "Directions are defined relative to the camera view:\n"
        "  left/right = horizontal in the image\n"
        "  front = closer to camera, behind = farther from camera\n\n"
        "Reply with exactly: yes or no"
    )
