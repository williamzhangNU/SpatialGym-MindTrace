"""CameraReloc task — SceneCfg, EnvCfg, and VLMEnvCfg for camera relocalization."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


# Difficulty: (min_steps, max_steps) in BFS distance from goal
_DIFFICULTY_RANGES: dict[int, tuple[int, int]] = {
    1: (1, 5),    # easy
    2: (6, 10),   # medium
    3: (11, 20),  # hard
}

# 4 cardinal yaw directions, 90° increments (East / North / West / South)
# Action turn_left = +1, turn_right = -1, turnaround = +2  (all mod 4)
_YAW_ANGLES = [0.0, 1.5707963, 3.1415927, 4.7123890]   # 0, π/2, π, 3π/2

# Forward (dx, dy) per yaw_idx: East=(+1,0) North=(0,+1) West=(-1,0) South=(0,-1)
_FORWARD_DX = [1, 0, -1,  0]
_FORWARD_DY = [0, 1,  0, -1]


@configclass
class CameraRelocSceneCfg(BaseSpatialSceneCfg):
    """Camera Relocalization scene — loads an indoor scene USD as static geometry.

    The scene USD provides its own floor, walls, furniture and lighting.
    The inherited ground plane and dome light are disabled.
    """

    ground = None
    dome_light = None

    # Placeholder — replaced at runtime with MultiUsdFileCfg(usd_path=[...])
    scene_asset: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/scene",
        spawn=sim_utils.UsdFileCfg(usd_path="__placeholder__"),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
        width=512,
        height=512,
        data_types=["rgb"],
    )


@configclass
class CameraRelocEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Camera Relocalization environment.

    Actions (9 total):
        noop, move_forward, move_backward, strafe_left, strafe_right,
        turn_left (90°), turn_right (90°), turnaround (180°), submit

    The agent observes a goal image and navigates to match that viewpoint.
    Difficulty controls BFS distance from initial to goal in (x, y, yaw) space.
    """

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: CameraRelocSceneCfg = CameraRelocSceneCfg(
        num_envs=1,
        env_spacing=50.0,        # large spacing for indoor scenes
        replicate_physics=False,  # required for MultiUsdFileCfg
    )

    # Scene USD paths — one per variation (K entries); filled before constructing env
    scene_usds: list[str] = field(default_factory=list)

    # Navigation parameters
    move_step: float = 0.5       # metres per translation step
    nav_height: float = 1.6      # camera height above floor (metres)
    floor_hit_max_z: float = 0.15  # max hit-z for walkable (below = floor, above = furniture)
    grid_search_radius: float = 10.0  # half-width of walkable grid search (metres)

    # Difficulty: BFS steps in (x,y,yaw_idx) state space
    difficulty: int = 1  # 1=easy(1-5), 2=medium(6-10), 3=hard(11-20)

    max_episode_steps: int = 30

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

    def __post_init__(self) -> None:
        super().__post_init__()


@dataclass
class CameraRelocVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Camera Relocalization task."""

    action_set: list[str] = field(default_factory=lambda: [
        "noop",
        "move_forward",
        "move_backward",
        "strafe_left",
        "strafe_right",
        "turn_left",
        "turn_right",
        "turnaround",
        "submit",
    ])
    system_prompt_template: str = (
        "You are navigating a first-person camera to match a goal viewpoint.\n\n"
        "First turn: two images — GOAL viewpoint then your CURRENT viewpoint.\n"
        "Later turns: one image — your CURRENT viewpoint.\n\n"
        "Actions:\n"
        "  move_forward  — move {step}m forward\n"
        "  move_backward — move {step}m backward\n"
        "  strafe_left   — move {step}m sideways left\n"
        "  strafe_right  — move {step}m sideways right\n"
        "  turn_left     — rotate 90° left (counterclockwise)\n"
        "  turn_right    — rotate 90° right (clockwise)\n"
        "  turnaround    — rotate 180°\n"
        "  submit        — submit when your view matches the goal\n"
        "  noop          — skip this turn\n\n"
        "Reply with exactly one action."
    )
