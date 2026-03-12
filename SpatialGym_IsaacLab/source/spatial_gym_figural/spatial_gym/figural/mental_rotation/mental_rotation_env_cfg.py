"""MentalRotation task — SceneCfg, EnvCfg, and VLMEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, BaseSpatialSceneCfg, VLMEnvCfg


@configclass
class MentalRotationSceneCfg(BaseSpatialSceneCfg):
    """Scene config for Mental Rotation — inherits ground + light from base."""

    # TODO: add per-env rigid objects (reference + candidates) with {ENV_REGEX_NS}/... paths
    # TODO: add TiledCamera for VLM observation rendering


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Mental Rotation environment."""

    action_space = 1
    observation_space = 1
    state_space = 0

    scene: MentalRotationSceneCfg = MentalRotationSceneCfg(num_envs=1, env_spacing=4.0)

    rotation_range: tuple[float, float] = (-180.0, 180.0)  # degrees
    num_choices: int = 4  # number of candidate objects


@dataclass
class MentalRotationVLMEnvCfg(VLMEnvCfg):
    """VLM env config for Mental Rotation task."""

    action_set: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    system_prompt_template: str = (
        "You are evaluating a mental rotation task. "
        "Given a reference 3D object and {num_choices} rotated candidates, "
        "identify which candidate matches the reference. "
        "Reply with a single letter: A, B, C, or D."
    )
