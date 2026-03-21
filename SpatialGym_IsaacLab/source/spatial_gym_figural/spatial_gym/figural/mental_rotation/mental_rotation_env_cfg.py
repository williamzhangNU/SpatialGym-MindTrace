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


@dataclass
class MentalRotationAssetCfg:
    """Asset selection config. Empty manifest = use default shapes."""

    manifest: str = ""


@configclass
class MentalRotationSceneCfg(BaseSpatialSceneCfg):
    """Mental Rotation scene — kinematic object, axis markers, and a fixed camera.

    No ground plane (studio-like void). Target at origin with bbox <= 1.
    Camera pose is set at runtime via ``set_world_poses_from_view``.
    """

    # Disable inherited ground plane
    ground = None

    # Studio lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.85, 0.85, 0.85)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.SphereLightCfg(
            intensity=8000.0,
            color=(1.0, 0.98, 0.95),
            radius=0.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.5, -1.5, 2.5)),
    )

    # Target object — floating above ground, no gravity
    target_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.ConeCfg(radius=0.3, height=0.8,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0)),
                sim_utils.CuboidCfg(size=(0.6, 0.6, 0.6),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0)),
                sim_utils.CylinderCfg(radius=0.25, height=0.8,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0)),
                sim_utils.CapsuleCfg(radius=0.2, height=0.8,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0)),
                sim_utils.SphereCfg(radius=0.4,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0)),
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
        width=512,
        height=512,
        data_types=["rgb"],
    )


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the multi-turn Mental Rotation environment."""

    action_space = 2  # (direction_index, multiplier) — see MentalRotationVLMEnv._text_to_tensor
    observation_space = 1
    state_space = 0

    scene: MentalRotationSceneCfg = MentalRotationSceneCfg(
        num_envs=1, env_spacing=4, replicate_physics=False,
    )

    assets: MentalRotationAssetCfg = MentalRotationAssetCfg()

    rotation_step_deg: float = 30.0
    success_threshold_deg: float = 15.0
    max_episode_steps: int = 20

    # Kinematics only
    decimation: int = 1
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.1, render_interval=1, gravity=(0.0, 0.0, 0.0),
    )

    # Viewport camera (debug): looks at env 0's floating object
    viewer: ViewerCfg = ViewerCfg(
        eye=_CAMERA_EYE,
        lookat=_OBJECT_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    @property
    def max_multiplier(self) -> int:
        """Max rotation multiplier so a single step never exceeds 180 deg."""
        return int(180.0 / self.rotation_step_deg)


@dataclass
class MentalRotationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for multi-turn Mental Rotation task."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "+x", "-x", "+y", "-y", "+z", "-z"]
    )
    system_prompt_template: str = (
        "Rotate a 3D object to match a goal orientation.\n"
        "Turn 1: two images — GOAL (1st) and CURRENT (2nd).\n"
        "Later turns: one image — CURRENT after your last action.\n\n"
        "Actions: {axis} [N] — rotate N*30deg around axis (N defaults to 1).\n"
        "Axes: +x, -x, +y, -y, +z, -z, noop\n"
        "Axis colors in image: RED = X, BLUE = Y, YELLOW = Z.\n"
        "Examples: +x (30deg), -z 3 (-90deg), noop\n\n"
        "Reply with exactly one action."
    )
