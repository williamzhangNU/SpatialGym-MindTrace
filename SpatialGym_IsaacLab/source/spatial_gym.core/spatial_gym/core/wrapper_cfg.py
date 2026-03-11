"""WrapperCfg and RenderCfg — configuration for VLM wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RenderCfg:
    """Rendering parameters for VLM observation images."""

    image_width: int = 256
    image_height: int = 256
    fov: float = 60.0
    output_format: str = "png"  # "png" or "jpeg"


@dataclass
class WrapperCfg:
    """Base wrapper configuration. Task wrappers extend this."""

    render: RenderCfg = field(default_factory=RenderCfg)
    action_set: list[str] = field(default_factory=list)
    system_prompt_template: str = ""
