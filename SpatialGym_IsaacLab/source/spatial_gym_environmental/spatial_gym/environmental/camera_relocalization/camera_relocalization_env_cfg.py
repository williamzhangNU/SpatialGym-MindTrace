"""CameraReloc task — SceneCfg, EnvCfg, and VLMEnvCfg for camera relocalization."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


# Difficulty → D score range
# D = path_length × (1 - weighted_coverage_auc) × (1 - weighted_relevance_auc)
# Based on 294-sample distribution: 25%=1.1, 50%=2.1, 75%=4.7
# D = path_length × (1 - weighted_coverage_auc) × (1 - weighted_relevance_auc)
# Based on 470-sample distribution (0.25m grid, 0.5m step, forward-only):
# 25%=2.1, 50%=4.3, 75%=8.2
_DIFFICULTY_D_RANGES: dict[int, tuple[float, float]] = {
    1: (0.0, 5.0),      # Easy:   ~57% samples
    2: (5.0, 10.0),     # Medium: ~23% samples
    3: (10.0, 50.0),    # Hard:   ~19% samples
}

# 4 cardinal yaw directions, 90° increments (East / North / West / South)
# Action turn_left = +1, turn_right = -1, turnaround = +2  (all mod 4)
_YAW_ANGLES = [0.0, 1.5707963, 3.1415927, 4.7123890]   # 0, π/2, π, 3π/2

# Forward (dx, dy) per yaw_idx: East=(+1,0) North=(0,+1) West=(-1,0) South=(0,-1)
_FORWARD_DX = [1, 0, -1,  0]
_FORWARD_DY = [0, 1,  0, -1]


@configclass
class CameraRelocSceneCfg(BaseSpatialSceneCfg):
    """Camera Relocalization scene — loads an indoor scene USD as static geometry."""

    ground = None
    dome_light = None  # Lighting is set up per-dataset in env._setup_scene()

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

    scene_usds: list[str] = field(default_factory=list)

    camera_width: int = 1024
    camera_height: int = 1024
    num_render_warmup: int = 8

    lighting: str = "interioragent"

    # Navigation parameters
    move_step: float = 0.5       # metres per translation step (= 2 grid cells of 0.25m)
    nav_height: float = 1.6      # camera height above floor (metres)
    floor_hit_max_z: float = 0.15
    grid_search_radius: float = 10.0

    # Difficulty: D score range
    difficulty: int = 1  # 1=easy, 2=medium, 3=hard

    max_episode_steps: int = 60

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.1,
        render_interval=1,
        gravity=(0.0, 0.0, 0.0),
        render=sim_utils.RenderCfg(
            rendering_mode="quality",
            enable_dl_denoiser=True,
            antialiasing_mode="DLAA",
            samples_per_pixel=4,
            enable_translucency=True,
            enable_reflections=True,
            enable_global_illumination=True,
            enable_direct_lighting=True,
            enable_shadows=True,
            enable_ambient_occlusion=True,
        ),
    )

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
        "  move_forward  — move 0.5m forward\n"
        "  turn_left     — rotate 90° left (counterclockwise)\n"
        "  turn_right    — rotate 90° right (clockwise)\n"
        "  turnaround    — rotate 180°\n"
        "  submit        — submit when your view matches the goal\n"
        "  noop          — skip this turn\n\n"
        "Reply with exactly one action."
    )
