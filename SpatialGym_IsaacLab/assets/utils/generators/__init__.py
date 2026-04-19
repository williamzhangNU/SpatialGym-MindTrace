"""Aggregated generator registry across task categories.

Generators live under category sub-packages (``figural``, ``environmental``);
this module merges their ``GENERATORS`` dicts so ``generate_asset.py`` can
dispatch by type name without caring where each generator lives.
"""

from __future__ import annotations

from types import ModuleType

from . import environmental, figural

GENERATORS: dict[str, tuple[ModuleType, str]] = {
    **figural.GENERATORS,
    **environmental.GENERATORS,
}

__all__ = ["GENERATORS", "figural", "environmental"]
