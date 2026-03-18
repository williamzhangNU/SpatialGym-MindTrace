"""VLMEnvCfg and VLMImageCfg — configuration for VLM environments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VLMImageCfg:
    """Image capture settings for VLM observations (distinct from Isaac Lab render settings)."""

    image_width: int = 256
    image_height: int = 256
    fov: float = 60.0
    output_format: str = "png"  # "png" or "jpeg"


@dataclass
class VLMEnvCfg:
    """Base VLM env config. ``action_set[0]`` must be the null/no-op action."""

    vlm_image: VLMImageCfg = field(default_factory=VLMImageCfg)
    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
