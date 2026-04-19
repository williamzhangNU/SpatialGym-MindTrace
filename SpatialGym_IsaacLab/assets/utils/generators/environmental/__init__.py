"""Environmental (navigation) asset generators — placeholder.

No generators yet. Follow the pattern in ``../figural/`` when adding one:
implement ``add_args(parser)`` and ``run(args)`` in a new module, then
register it in the ``GENERATORS`` dict below.
"""

from __future__ import annotations

from types import ModuleType

GENERATORS: dict[str, tuple[ModuleType, str]] = {}

__all__ = ["GENERATORS"]
