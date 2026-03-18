"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


@dataclass
class MentalRotationAssetCfg:
    """Asset selection config for Mental Rotation."""

    manifest: str = "figural/objaverse_test/manifest.json"


@configclass
class MentalRotationSceneCfg(BaseSpatialSceneCfg):
    """Mental Rotation scene. Objects assumed within a consistent scale range,
    so ground, light, and camera are fixed — only the target USD varies per env."""

    target_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_object",
        spawn=sim_utils.UsdFileCfg(usd_path="placeholder.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, -1.5, 1.0),
            rot=(0.8660254, 0.5, 0.0, 0.0),
            convention="world",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
        ),
        width=256,
        height=256,
        data_types=["rgb"],
    )


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Mental Rotation environment."""

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: MentalRotationSceneCfg = MentalRotationSceneCfg(
        num_envs=1, env_spacing=4.0, replicate_physics=False,
    )

    assets: MentalRotationAssetCfg = MentalRotationAssetCfg()
    rotation_range: tuple[float, float] = (-180.0, 180.0)  # degrees


@dataclass
class MentalRotationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Mental Rotation task."""

    action_set: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    system_prompt_template: str = (
        "You are evaluating a mental rotation task. "
        "Given a reference 3D object and rotated candidates, "
        "identify which candidate matches the reference. "
        "Reply with a single letter: A, B, C, or D."
    )
