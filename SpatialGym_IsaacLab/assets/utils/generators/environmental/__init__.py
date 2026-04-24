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

GENERATORS: dict[str, tuple[ModuleType, str]] = {}

__all__ = ["GENERATORS"]
