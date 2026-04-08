"""Shared scene configurations for spatial reasoning tasks."""

from .grid_scene import GridSceneCfg
from .studio_booth import (
    CheckerboardSceneCfg,
    GallerySceneCfg,
    MinimalSceneCfg,
    StudioBoothSceneCfg,
    StudioBrightSceneCfg,
    StudioDarkSceneCfg,
    WorkshopSceneCfg,
)

__all__ = [
    "GridSceneCfg",
    "StudioBoothSceneCfg",
    "StudioBrightSceneCfg",
    "StudioDarkSceneCfg",
    "GallerySceneCfg",
    "WorkshopSceneCfg",
    "MinimalSceneCfg",
    "CheckerboardSceneCfg",
]
