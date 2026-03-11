"""MentalRotation task — EnvCfg and VLMEnvWrapperCfg."""

from __future__ import annotations

from dataclasses import dataclass, field

from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialEnvCfg, WrapperCfg


@configclass
class MentalRotationEnvCfg(BaseSpatialEnvCfg):
    """Configuration for the Mental Rotation environment.

    Task-specific fields extend BaseSpatialEnvCfg.
    Scene assets should be declared as InteractiveSceneCfg fields.
    """

    # Spaces (discrete action: choose which object matches)
    action_space = 1
    observation_space = 1
    state_space = 0

    # Task-specific
    rotation_range: tuple[float, float] = (-180.0, 180.0)  # degrees
    num_choices: int = 4  # number of candidate objects


@dataclass
class MentalRotationVLMEnvWrapperCfg(WrapperCfg):
    """VLM env wrapper configuration for Mental Rotation task."""

    action_set: list[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    system_prompt_template: str = (
        "You are evaluating a mental rotation task. "
        "Given a reference 3D object and {num_choices} rotated candidates, "
        "identify which candidate matches the reference. "
        "Reply with a single letter: A, B, C, or D."
    )
