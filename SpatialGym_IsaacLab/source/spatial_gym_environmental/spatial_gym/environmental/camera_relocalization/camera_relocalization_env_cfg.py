"""CameraRelocalization task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


@configclass
class CameraRelocalizationSceneCfg(BaseSpatialSceneCfg):
    """Camera Relocalization scene — loads an indoor scene USD as static geometry.

    Lighting is set dynamically in ``CameraRelocalizationEnv.__init__`` based on
    the dataset type (``interioragent`` / ``internscenes-gen`` / ``scenesmith``)
    via :func:`navigation_utils.configure_lighting`.
    """

    ground = None
    dome_light = None       # Set dynamically per dataset type
    distant_light = None    # internscenes-gen only
    point_light = None      # scenesmith only

    scene_asset: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/scene",
        spawn=sim_utils.UsdFileCfg(usd_path="__placeholder__"),
    )

    # TiledCameraCfg requires width/height (MISSING in isaaclab); these
    # placeholders are overwritten by BaseSpatialEnv.__init__ using
    # cfg.camera_width / cfg.camera_height.
    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )


@configclass
class CameraRelocalizationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Camera Relocalization environment.

    Actions (tensor shape ``(N, 2)`` — ``[action_idx, multiplier]``):
        noop, move_forward [N], turn_left, turn_right, turnaround, done.

    The agent observes a goal image and navigates to match that viewpoint.
    Difficulty is based on D score combining path length and FOV overlap.
    """

    action_space = 2  # (action_index, multiplier)
    observation_space = 1
    state_space = 0

    scene: CameraRelocalizationSceneCfg = CameraRelocalizationSceneCfg(
        num_envs=1,
        env_spacing=50.0,
        replicate_physics=False,
    )

    # RTX path tracing needs more frames than the default to converge.
    num_render_warmup: int = 8

    # Navigation parameters
    move_step: float = 0.5       # metres per translation step (= 2 grid cells of 0.25m)
    nav_height: float = 1.6      # camera height above floor (metres)

    # Difficulty: D score range
    difficulty: int = 1  # 1=easy, 2=medium, 3=hard

    # Lighting: backdrop visibility (True = white/textured bg, False = black bg)
    visible_in_primary_ray: bool = True

    max_episode_steps: int = 60

    viewer: ViewerCfg = ViewerCfg(
        eye=(0.0, 0.0, 30.0),
        lookat=(0.0, 0.0, 0.0),
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        """Camera Relocalization task-specific settings for logging."""
        return {
            "move_step": self.move_step,
            "nav_height": self.nav_height,
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.render = sim_utils.RenderCfg(rendering_mode="quality")


@dataclass
class CameraRelocalizationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Camera Relocalization task."""

    action_set: list[str] = field(default_factory=lambda: [
        "noop",
        "move_forward",
        "turn_left",
        "turn_right",
        "turnaround",
        "done",
    ])
    system_prompt_template: str = (
        "You are a camera agent navigating an indoor scene to match a target viewpoint.\n\n"
        "Objective: Move to the exact position and facing direction shown in the GOAL image.\n\n"
        "Image input:\n"
        "  Turn 1 — two images: GOAL (the target view) then CURRENT (your view now).\n"
        "  Turn 2+ — one image: CURRENT (your view now).\n\n"
        "Actions (discrete grid, {step}m steps, 90° rotations; append N to move N steps):\n"
        "  move_forward [N] — move N×{step}m forward (default 1)\n"
        "  turn_left        — rotate 90° counterclockwise\n"
        "  turn_right       — rotate 90° clockwise\n"
        "  turnaround       — rotate 180°\n"
        "  done             — declare your current view matches the goal\n"
        "  noop             — do nothing (avoid using)\n\n"
        "Note: Walls and furniture are physical obstacles. "
        "If move_forward is blocked, you stay in place.\n\n"
        "Strategy:\n"
        "  1. Study the GOAL image — identify furniture, walls, windows, and room layout.\n"
        "  2. Compare GOAL to CURRENT — determine your approximate location and facing.\n"
        "  3. Navigate step by step toward the goal viewpoint.\n"
        "  4. Use done only when both position and facing direction match the GOAL.\n\n"
        "Examples: move_forward, move_forward 3, turn_left, turnaround, done\n"
        "Reply with exactly one action."
    )
