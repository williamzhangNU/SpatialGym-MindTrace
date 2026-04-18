"""Perspective Taking (T3) -- SceneCfg, EnvCfg, and VLMEnvCfg.

Agent orbits a camera around a CLEVR scene (loaded from manifest) and finds
the viewpoint that matches a pre-rendered target image.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ViewerCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, VLMEnvCfg
from spatial_gym.core.scenes import TiledFloorSceneCfg

from .constants import CAMERA_DISTANCE, SCENE_CENTER

# Fallback object material (used when no manifest is provided)
_FALLBACK_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.6, 0.6, 0.6), roughness=0.65, metallic=0.0,
)


@configclass
class PerspectiveTakingSceneCfg(TiledFloorSceneCfg):
    """Tiled-floor scene with CLEVR objects and orbital camera.

    No avatar marker — the target viewpoint is given as a rendered image.
    """

    def _build_tiles(self, **_) -> None:  # type: ignore[override]
        # 12×12 tiles of 0.8 m each — matches CAMERA_DISTANCE=3.5 orbit scale
        super()._build_tiles(n=12, size=0.8)

    # CLEVR objects — fallback is a single cube; manifest overrides with MultiUsdFileCfg
    target_scene: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_scene",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[
                sim_utils.CuboidCfg(size=(0.3, 0.3, 0.3), visual_material=_FALLBACK_MATERIAL),
            ],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            random_choice=False,
        ),
        # z=0.16 — tile top is at 0.01 m, cube half-height is 0.15 m
        init_state=RigidObjectCfg.InitialStateCfg(pos=(SCENE_CENTER[0], SCENE_CENTER[1], 0.16)),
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
class PerspectiveTakingEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Perspective Taking (T3) environment."""

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: PerspectiveTakingSceneCfg = PerspectiveTakingSceneCfg(
        num_envs=1, env_spacing=500.0, replicate_physics=False,
    )

    max_episode_steps: int = 20
    difficulty: int = 1   # 1=easy, 2=medium, 3=hard

    viewer: ViewerCfg = ViewerCfg(
        eye=(CAMERA_DISTANCE, 0.0, CAMERA_DISTANCE * 0.6),
        lookat=SCENE_CENTER,
        origin_type="env",
        env_index=0,
        resolution=(2560, 1440),
    )

    def task_settings(self) -> dict:
        return {
            "difficulty": self.difficulty,
            "max_episode_steps": self.max_episode_steps,
        }


@dataclass
class PerspectiveTakingVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Perspective Taking (T3)."""

    action_set: list[str] = field(
        default_factory=lambda: ["+az", "-az", "+el", "-el", "submit"]
    )
    system_prompt_template: str = (
        "You are looking at a 3D scene with colored geometric objects on a checkerboard floor.\n\n"
        "Your task: orbit the camera to find the viewpoint that matches the TARGET IMAGE shown\n"
        "on the first turn. When your current view matches the target, call submit.\n\n"
        "Camera controls (orbital, fixed scene centre):\n"
        "  +az / -az  -- move along a latitude circle (east / west), 30 deg per step\n"
        "  +el / -el  -- move along a longitude arc (up / down), 30 deg per step\n"
        "                elevation range: 30 deg (low) to 90 deg (overhead)\n\n"
        "  submit     -- confirm your current view matches the target\n\n"
        "First turn shows: TARGET IMAGE then your current view.\n"
        "Later turns show your current view only.\n"
        "Reply with exactly one action."
    )
