"""CameraReloc task — SceneCfg, EnvCfg, and VLMEnvCfg for camera relocalization."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


@configclass
class CameraRelocSceneCfg(BaseSpatialSceneCfg):
    """Camera Relocalization scene — loads an indoor scene USD as static geometry."""

    ground = None
    dome_light = None  # Lighting is baked into the USD during preprocessing

    scene_asset: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/scene",
        spawn=sim_utils.UsdFileCfg(usd_path="__placeholder__"),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )


@configclass
class CameraRelocEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Camera Relocalization environment.

    Actions (6 total):
        noop, move_forward, turn_left (90°), turn_right (90°),
        turnaround (180°), submit

    The agent observes a goal image and navigates to match that viewpoint.
    Difficulty is based on D score combining path length and FOV overlap.
    """

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: CameraRelocSceneCfg = CameraRelocSceneCfg(
        num_envs=1,
        env_spacing=50.0,
        replicate_physics=False,
    )

    # Camera resolution override (base default: 512×512)
    camera_width: int = 1024
    camera_height: int = 1024

    # Render warmup override — RTX path tracing needs more frames to converge
    num_render_warmup: int = 8

    # Navigation parameters
    move_step: float = 0.5       # metres per translation step (= 2 grid cells of 0.25m)
    nav_height: float = 1.6      # camera height above floor (metres)

    # Difficulty: D score range
    difficulty: int = 1  # 1=easy, 2=medium, 3=hard

    max_episode_steps: int = 60

    viewer: ViewerCfg = ViewerCfg(
        eye=(0.0, 0.0, 30.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "move_step": self.move_step,
            "nav_height": self.nav_height,
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class CameraRelocVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Camera Relocalization task."""

    action_set: list[str] = field(default_factory=lambda: [
        "noop",
        "move_forward",
        "turn_left",
        "turn_right",
        "turnaround",
        "submit",
    ])
    system_prompt_template: str = (
        "You are a camera agent navigating an indoor scene to match a target viewpoint.\n\n"
        "Objective: Move to the exact position and facing direction shown in the GOAL image.\n\n"
        "Image input:\n"
        "  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).\n"
        "  Turn 2+ — one image: CURRENT (your view now).\n\n"
        "Actions (discrete grid, {step}m steps, 90° rotations):\n"
        "  move_forward  — move {step}m in the direction you are facing\n"
        "  turn_left     — rotate 90° counterclockwise\n"
        "  turn_right    — rotate 90° clockwise\n"
        "  turnaround    — rotate 180°\n"
        "  submit        — declare your current view matches the goal\n"
        "  noop          — do nothing (avoid using)\n\n"
        "Note: Walls and furniture are physical obstacles — you cannot walk through them. "
        "If your move_forward is blocked, you will stay in place and be told so next turn. "
        "Turn to face a clear direction before moving.\n\n"
        "Strategy:\n"
        "  1. Study the GOAL image — identify furniture, walls, windows, and room layout.\n"
        "  2. Compare GOAL to CURRENT — determine your approximate location and the direction "
        "you need to face.\n"
        "  3. Navigate step by step toward the goal viewpoint.\n"
        "  4. Submit only when both your position and facing direction match the GOAL image.\n\n"
        "Examples: move_forward, turn_left, turn_right, turnaround, submit, noop\n"
        "Reply with exactly one action name."
    )
