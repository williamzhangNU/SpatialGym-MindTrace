"""Shared scene configurations for spatial reasoning tasks."""

from .grid_scene import GridSceneCfg
from .studio_booth import StudioBoothSceneCfg
from .tiled_floor import TiledFloorSceneCfg
from .mental_rotation_studio import MentalRotationStudioSceneCfg

__all__ = [
    "GridSceneCfg",
    "StudioBoothSceneCfg",
    "TiledFloorSceneCfg",
    "MentalRotationStudioSceneCfg",
]
