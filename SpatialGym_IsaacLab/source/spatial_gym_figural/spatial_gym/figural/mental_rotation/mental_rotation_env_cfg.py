"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg for multi-turn rotation."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.figural.studio_scene import StudioBoothSceneCfg

from .constants import CAMERA_EYE, OBJECT_CENTER

# Object material — neutral gray, matte
_OBJECT_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.85, metallic=0.0,
)


@configclass
class MentalRotationSceneCfg(StudioBoothSceneCfg):
    """Mental Rotation scene — studio booth with floating rigid object.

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
            random_choice=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=OBJECT_CENTER),
    )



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
        default_factory=lambda: [
            "noop", "turntable+", "turntable-",
            "tilt+", "tilt-", "roll+", "roll-", "done",
        ]
    )
    system_prompt_template: str = (
        "Rotate a 3D object to match a goal orientation.\n\n"
        "First turn: two images — GOAL then CURRENT.\n"
        "Later turns: one image — CURRENT after your last action.\n\n"
        "Actions (each step = {step_deg}°, append N to rotate N steps; default 1):\n"
        "  turntable+/- — spin the object left/right (around the vertical axis).\n"
        "  tilt+/-       — tilt the object forward/backward.\n"
        "  roll+/-       — roll the object clockwise/counterclockwise.\n"
        "  done          — submit when current matches goal.\n"
        "  noop          — skip this turn.\n\n"
        "Cost: each unit step costs 1 (e.g. turntable+ 3 costs 3). Minimize total cost.\n\n"
        "Examples: turntable+ 2, tilt-, roll+ 3, done, noop\n"
        "Reply with exactly one action."
    )
