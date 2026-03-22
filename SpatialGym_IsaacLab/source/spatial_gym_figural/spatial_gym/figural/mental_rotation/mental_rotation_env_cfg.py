"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg for multi-turn rotation."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg  # for override
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg
from spatial_gym.core.utils import look_at_quat
from spatial_gym.core.utils.visualization import make_axis_bar_cfg

# Scene geometry — shared between SceneCfg defaults and EnvCfg viewer
_OBJECT_CENTER = (0.0, 0.0, 0.5)  # target floats above ground
_CAMERA_EYE = (3.0, 3.0, 3.5)    # sensor camera position (per-env local)

# Mid-gray studio — floor slightly darker than walls for natural bounce
_FLOOR_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.22, 0.23, 0.25), roughness=0.65, metallic=0.0,
)
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.30, 0.31, 0.33), roughness=0.80, metallic=0.0,
)

# Pre-compute light orientations (DiskLight emits along local -Z)
_KEY_POS = (1.8, -1.4, 2.4)
_FILL_POS = (-1.6, 1.1, 1.9)
_RIM_POS = (-1.1, -1.8, 2.8)
_KEY_ROT = look_at_quat(_KEY_POS, _OBJECT_CENTER)
_FILL_ROT = look_at_quat(_FILL_POS, _OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, _OBJECT_CENTER)
# Object material — neutral gray, matte
_OBJECT_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0,
)


@dataclass
class MentalRotationAssetCfg:
    """Asset selection config. Empty manifest = use default shapes."""

    manifest: str = ""


@configclass
class MentalRotationSceneCfg(BaseSpatialSceneCfg):
    """Mental Rotation scene — mid-gray studio per env with soft 3-point lighting.

    Each env is an isolated studio booth with a floating object,
    large-radius soft three-point lighting, and neutral gray walls/floor.
    Camera pose is set at runtime via ``set_world_poses_from_view``.
    """

    # Override inherited ground — use per-env studio ground instead
    ground = None

    # Global ambient: weak dome fill (prevents pure-black shadows) 
    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=350.0, color=(0.95, 0.96, 1.00)),
    )

    # Per-env mid-gray studio booth
    booth_ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(size=(4.0, 4.0, 0.02), visual_material=_FLOOR_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftWall",
        spawn=sim_utils.CuboidCfg(size=(0.03, 4.0, 5.0), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.0, 0.0, 2.5)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=sim_utils.CuboidCfg(size=(4.0, 0.03, 5.0), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -2.0, 2.5)),
    )

    # Per-env soft 3-point lighting
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/KeyLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=12000.0, color=(1.00, 0.98, 0.96), radius=0.28,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_KEY_POS, rot=_KEY_ROT),
    )
    fill_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FillLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=4200.0, color=(0.92, 0.95, 1.00), radius=0.35,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_FILL_POS, rot=_FILL_ROT),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RimLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=6500.0, color=(0.97, 0.98, 1.00), radius=0.18,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_RIM_POS, rot=_RIM_ROT),
    )

    # Target object: floating above ground, no gravity
    target_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.ConeCfg(radius=0.3, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.CuboidCfg(size=(0.6, 0.6, 0.6), visual_material=_OBJECT_MATERIAL),
                sim_utils.CylinderCfg(radius=0.25, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.CapsuleCfg(radius=0.2, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.SphereCfg(radius=0.4, visual_material=_OBJECT_MATERIAL),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            random_choice=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=_OBJECT_CENTER),
    )

    # Axis reference bars with rotation arcs
    axis_x: AssetBaseCfg = make_axis_bar_cfg("x", center=_OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_y: AssetBaseCfg = make_axis_bar_cfg("y", center=_OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_z: AssetBaseCfg = make_axis_bar_cfg("z", center=_OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the multi-turn Mental Rotation environment."""

    action_space = 2  # (direction_index, multiplier) — see MentalRotationVLMEnv._text_to_tensor
    observation_space = 1
    state_space = 0

    scene: MentalRotationSceneCfg = MentalRotationSceneCfg(
        num_envs=1, env_spacing=6.0, replicate_physics=False,
    )

    assets: MentalRotationAssetCfg = MentalRotationAssetCfg()

    # Task settings
    rotation_step_deg: float = 30.0
    success_threshold_deg: float = 15.0
    max_episode_steps: int = 20
    difficulty: int = 1 # 1=easy (1-3 unit steps), 2=medium (4-6), 3=hard (7-10)
    random_goal: bool = True # False → goal is the asset's default pose (identity quaternion)


    # Viewport camera (debug): looks at env 0's floating object
    viewer: ViewerCfg = ViewerCfg(
        eye=_CAMERA_EYE,
        lookat=_OBJECT_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        """Mental Rotation task-specific settings for logging."""
        return {
            "rotation_step_deg": self.rotation_step_deg,
            "success_threshold_deg": self.success_threshold_deg,
            "difficulty": self.difficulty,
            "random_goal": self.random_goal,
            "max_episode_steps": self.max_episode_steps,
        }



@dataclass
class MentalRotationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for multi-turn Mental Rotation task."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "+x", "-x", "+y", "-y", "+z", "-z", "done"]
    )
    system_prompt_template: str = (
        "Rotate a 3D object to match a goal orientation.\n\n"
        "First turn: two images — GOAL then CURRENT.\n"
        "Later turns: one image — CURRENT after your last action.\n\n"
        "Actions:\n"
        "  {{axis}} [N] — rotate N steps (each step = {step_deg}°). N defaults to 1.\n"
        "  Axes: +x, -x, +y, -y, +z, -z\n"
        "  done — submit when current matches goal.\n"
        "  noop — skip this turn.\n\n"
        "Rotation direction:\n"
        "  Each axis arrow has a curved arc with an arrowhead showing the positive (+) direction.\n"
        "  +axis = follow the arc direction (counterclockwise from positive axis toward origin).\n"
        "  -axis = opposite to the arc (clockwise from the same viewpoint).\n\n"
        "Axis colors: RED = X, GREEN = Y, BLUE = Z.\n\n"
        "Cost: each unit step costs 1 (e.g. +x 3 costs 3). Minimize total cost.\n\n"
        "Examples: +x, -z 3, done, noop\n"
        "Reply with exactly one action."
    )
