"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg for multi-turn rotation."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg  # for override
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg
from spatial_gym.core.utils.visualization import make_axis_bar_cfg

# Scene geometry — shared between SceneCfg defaults and EnvCfg viewer
_OBJECT_CENTER = (0.0, 0.0, 0.5)  # target floats above ground
_CAMERA_EYE = (3.0, 3.0, 3.0)    # sensor camera position (per-env local)

# Dark booth wall material — matte, light-absorbing
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.06, 0.08, 0.11), roughness=0.95, metallic=0.0,
)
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
    """Mental Rotation scene — dark booth per env with 3-point lighting.

    Each env is an isolated dark booth with a floating object,
    three-point lighting, and a dark blue-gray ground plane.
    Camera pose is set at runtime via ``set_world_poses_from_view``.
    """

    # Override inherited ground — use per-env dark ground instead
    ground = None

    # ── Global ambient: very weak dome fill ──
    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=80.0, color=(0.22, 0.24, 0.28)),
    )

    # ── Per-env dark booth ──
    booth_ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 4.0, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.10, 0.13, 0.18), roughness=0.40, metallic=0.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftWall",
        spawn=sim_utils.CuboidCfg(size=(0.03, 4.0, 3.0), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.0, 0.0, 1.5)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=sim_utils.CuboidCfg(size=(4.0, 0.03, 3.0), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -2.0, 1.5)),
    )
    ceiling = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ceiling",
        spawn=sim_utils.CuboidCfg(size=(4.0, 4.0, 0.03), visual_material=_WALL_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),
    )

    # ── Per-env 3-point lighting ──
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/KeyLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=7000.0, color=(1.00, 0.97, 0.94), radius=0.6,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.6, -1.2, 2.3)),
    )
    fill_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FillLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=2200.0, color=(0.85, 0.90, 1.00), radius=0.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.4, 0.9, 1.8)),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RimLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=3200.0, color=(0.95, 0.97, 1.00), radius=0.4,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.0, -1.6, 2.6)),
    )

    # ── Target object — floating above ground, no gravity ──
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

    # Axis reference bars
    axis_x: AssetBaseCfg = make_axis_bar_cfg("x", center=_OBJECT_CENTER, bar_length=1.5)
    axis_y: AssetBaseCfg = make_axis_bar_cfg("y", center=_OBJECT_CENTER, bar_length=1.5)
    axis_z: AssetBaseCfg = make_axis_bar_cfg("z", center=_OBJECT_CENTER, bar_length=1.5)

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

    @property
    def max_multiplier(self) -> int:
        """Max rotation multiplier so a single step never exceeds 180 deg."""
        return int(180.0 / self.rotation_step_deg)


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
        "  {axis} [N] — rotate N steps (each step = 30 deg). N defaults to 1.\n"
        "  Axes: +x, -x, +y, -y, +z, -z\n"
        "  done — submit when current matches goal.\n"
        "  noop — skip this turn.\n\n"
        "Rotation direction (right-hand rule):\n"
        "  +axis = counterclockwise when looking from positive axis toward origin.\n"
        "  -axis = clockwise from the same viewpoint.\n\n"
        "Axis colors: RED = X, BLUE = Y, YELLOW = Z.\n\n"
        "Cost: each unit step costs 1 (e.g. +x 3 costs 3). Minimize total cost.\n\n"
        "Examples: +x, -z 3, done, noop\n"
        "Reply with exactly one action."
    )
