"""Figural (tabletop) asset generators.

Each module exposes ``add_args(parser)`` and ``run(args)``; ``GENERATORS``
maps the CLI type name to ``(module, help_text)`` so the top-level registry in
``assets/utils/generators/__init__.py`` can aggregate them with other categories.
"""

from __future__ import annotations

from types import ModuleType

from . import clevr, random_blocks, spatial_relation, voxelize_usd

GENERATORS: dict[str, tuple[ModuleType, str]] = {
    "clevr":            (clevr,            "CLEVR multi-object scenes (perspective-taking / mental-rotation)"),
    "random_blocks":    (random_blocks,    "Random connected-block shapes (mental-rotation)"),
    "spatial_relation": (spatial_relation, "Spatial relation scene pairs (targets + background)"),
    "voxelize":         (voxelize_usd,     "Convert mesh USD(s) to PointInstancer voxel USD(s)"),
}

__all__ = ["GENERATORS", "clevr", "random_blocks", "spatial_relation", "voxelize_usd"]
