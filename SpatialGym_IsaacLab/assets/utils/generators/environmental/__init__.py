"""Environmental (navigation) asset generators.

Each module exposes ``add_args(parser)`` and ``run(args)``; ``GENERATORS``
maps the CLI type name to ``(module, help_text)`` so the top-level registry
in ``assets/utils/generators/__init__.py`` can aggregate them.

The ``camera_relocalization/`` subdirectory holds task-specific preprocessing
(walkable-grid extraction, difficulty scoring, manifest generation) that only
the Camera Relocalization task consumes. Those scripts are **not** registered
here — invoke them directly.
"""

from __future__ import annotations

from types import ModuleType

from . import bake_scene_lighting

GENERATORS: dict[str, tuple[ModuleType, str]] = {
    "bake_scene_lighting": (
        bake_scene_lighting,
        "Bake per-dataset lighting prims into 3rd-party scene USDs (interioragent / internscenes-gen / scenesmith).",
    ),
}

__all__ = ["GENERATORS", "bake_scene_lighting"]
