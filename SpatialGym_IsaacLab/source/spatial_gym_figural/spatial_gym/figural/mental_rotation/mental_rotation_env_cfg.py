"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg for multi-turn rotation."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.core.scenes import CheckerboardSceneCfg, GallerySceneCfg
from spatial_gym.core.utils.visualization import make_axis_bar_cfg

from .constants import CAMERA_EYE, OBJECT_CENTER

# Object material — neutral gray, matte
_OBJECT_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0,
)


@configclass
class MentalRotationSceneCfg(GallerySceneCfg):
    """Mental Rotation scene — checkerboard ground with floating rigid object and axis bars.

    Camera pose is set at runtime via ``set_world_poses_from_view``.
    """

    # Target object: floating above ground, no gravity
    target_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.ConeCfg(radius=0.3, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.CuboidCfg(size=(0.6, 0.2, 0.3), visual_material=_OBJECT_MATERIAL),
                sim_utils.CylinderCfg(radius=0.25, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.CapsuleCfg(radius=0.2, height=0.8, visual_material=_OBJECT_MATERIAL),
                sim_utils.SphereCfg(radius=0.4, visual_material=_OBJECT_MATERIAL),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            random_choice=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=OBJECT_CENTER),
    )

    # Axis reference bars with rotation arcs
    axis_x: AssetBaseCfg = make_axis_bar_cfg("x", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_y: AssetBaseCfg = make_axis_bar_cfg("y", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_z: AssetBaseCfg = make_axis_bar_cfg("z", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the multi-turn Mental Rotation environment."""

    action_space = 2  # (direction_index, multiplier) — see MentalRotationVLMEnv._text_to_tensor
    observation_space = 1
    state_space = 0

    scene: MentalRotationSceneCfg = MentalRotationSceneCfg(
        num_envs=1, env_spacing=12.0, replicate_physics=False,
    )

    # Task settings
    rotation_step_deg: float = 30.0
    success_threshold_deg: float = 15.0
    max_episode_steps: int = 20
    difficulty: int = 1 # 1=easy (1-3 unit steps), 2=medium (4-6), 3=hard (7-10)
    random_goal: bool = True # False → goal is the asset's default pose (identity quaternion)

    # Viewport camera (debug): looks at env 0's floating object
    viewer: ViewerCfg = ViewerCfg(
        eye=CAMERA_EYE,
        lookat=OBJECT_CENTER,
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
