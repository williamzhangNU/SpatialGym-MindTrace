"""SpatialGym Environmental — environmental-scale spatial reasoning tasks.

Importing this module triggers gym registration for all environmental tasks.
"""

from . import novel_path_discovery  # noqa: F401 — triggers gym.register()
