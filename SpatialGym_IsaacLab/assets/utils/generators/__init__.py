"""Generator registry for SpatialGym asset generation.

Each generator module exposes ``add_args(parser)`` and ``run(args)``.  To add a
new generator, drop a module in this package and register it in ``GENERATORS``.
"""

from __future__ import annotations

from types import ModuleType

from . import clevr, random_blocks, spatial_relation

GENERATORS: dict[str, tuple[ModuleType, str]] = {
    "clevr": (clevr, "CLEVR multi-object scenes (perspective-taking / mental-rotation)"),
    "random_blocks": (random_blocks, "Random connected-block shapes (mental-rotation)"),
    "spatial_relation": (spatial_relation, "Spatial relation scene pairs (targets + background)"),
}

__all__ = ["GENERATORS", "clevr", "random_blocks", "spatial_relation"]
