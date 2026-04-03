"""SpatialGym Figural — figural-scale spatial reasoning tasks.

Importing this module triggers gym registration for all figural tasks.
"""

from . import active_closure  # noqa: F401 — triggers gym.register()
from . import clevr_spatial  # noqa: F401 — triggers gym.register()
from . import mental_rotation  # noqa: F401 — triggers gym.register()
from . import scene_mental_rotation  # noqa: F401 — triggers gym.register()
from . import perspective_taking  # noqa: F401 — triggers gym.register()
