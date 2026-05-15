"""SpatialGym Environmental — environmental-scale spatial reasoning tasks.

Importing this module triggers gym registration for ready tasks.
"""

from . import camera_relocalization  # noqa: F401 — triggers gym.register()
from . import novel_path_discovery  # noqa: F401 — package present; gym.register disabled until Phase C
