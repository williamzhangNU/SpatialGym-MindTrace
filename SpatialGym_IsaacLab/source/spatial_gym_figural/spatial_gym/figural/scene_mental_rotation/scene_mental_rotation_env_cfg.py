"""SceneMentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg.

Similar to MentalRotation but operates on multi-object CLEVR-style scenes
loaded from pre-generated USD files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.core.utils.visualization import make_axis_bar_cfg
from spatial_gym.figural.studio_scene import StudioBoothSceneCfg

from .constants import CAMERA_EYE, OBJECT_CENTER


@configclass
class SceneMentalRotationSceneCfg(StudioBoothSceneCfg):
    """Studio booth with a floating CLEVR scene (loaded from USD) and axis bars.

    The target_object spawner is overridden at runtime when a manifest is
    provided — ``MultiUsdFileCfg`` replaces the default ``MultiAssetSpawnerCfg``.
    """

    # Target scene: loaded from USD, floating, no gravity
    target_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                # Fallback shapes when no manifest is provided
                sim_utils.CuboidCfg(
                    size=(0.5, 0.5, 0.5),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.6, 0.6, 0.6), roughness=0.65,
                    ),
                ),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            random_choice=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=OBJECT_CENTER),
    )

    # Axis reference bars with rotation arcs
    axis_x = make_axis_bar_cfg("x", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_y = make_axis_bar_cfg("y", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)
    axis_z = make_axis_bar_cfg("z", center=OBJECT_CENTER, bar_length=1.5, show_rotation_arc=True)


@configclass
class SceneMentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for scene-level mental rotation.

    Like MentalRotation, but the object is a multi-part CLEVR scene loaded from USD.
    Requires ``manifest`` pointing to a directory of generated scene USDs.
    """

    action_space = 2  # (direction_index, multiplier)
    observation_space = 1
    state_space = 0

    scene: SceneMentalRotationSceneCfg = SceneMentalRotationSceneCfg(
        num_envs=1, env_spacing=12.0, replicate_physics=False,
    )

    # Task settings
    rotation_step_deg: float = 30.0
    success_threshold_deg: float = 15.0
    max_episode_steps: int = 20
    difficulty: int = 1   # 1=easy (1-3 unit steps), 2=medium (4-6), 3=hard (7-10)
    random_goal: bool = True

    viewer: ViewerCfg = ViewerCfg(
        eye=CAMERA_EYE,
        lookat=OBJECT_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "rotation_step_deg": self.rotation_step_deg,
            "success_threshold_deg": self.success_threshold_deg,
            "difficulty": self.difficulty,
            "random_goal": self.random_goal,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class SceneMentalRotationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for scene-level mental rotation."""

    action_set: list[str] = field(
        default_factory=lambda: ["noop", "+x", "-x", "+y", "-y", "+z", "-z", "done"]
    )
    system_prompt_template: str = (
        "Rotate a 3D scene to match a goal orientation.\n\n"
        "The scene contains multiple colored geometric objects (cubes, spheres, cylinders).\n"
        "You must rotate the ENTIRE scene as a rigid body to match the goal.\n\n"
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
