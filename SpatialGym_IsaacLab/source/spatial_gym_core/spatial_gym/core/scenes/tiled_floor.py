"""Open-sky scene with a procedural checkerboard tile floor.

Suitable for orbital-camera tasks (no enclosing walls).  All assets are
``AssetBaseCfg`` + ``*Cfg(size, visual_material)`` with no ``rigid_props`` or
``collision_props`` — i.e. pure visual, static, no collider overhead.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialSceneCfg
from spatial_gym.core.utils import XformCfg, look_at_quat

# Scene center used for sun-light orientation
_SCENE_CENTER = (0.0, 0.0, 0.5)

# Checkerboard tile materials — light tile deliberately mid-gray (not near-white) so it
# reads as a tile even under bright lights and does not wash out pale-coloured objects.
_TILE_DARK = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.12, 0.12, 0.14), roughness=0.70, metallic=0.0,
)
_TILE_LIGHT = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.55, 0.55, 0.52), roughness=0.65, metallic=0.0,
)

_TILE_THICK = 0.01  # tile slab thickness; tile extends from z = 0 down to z = -_TILE_THICK


@configclass
class TiledFloorSceneCfg(BaseSpatialSceneCfg):
    """Open-sky scene with a procedural checkerboard tile floor.

    Subclasses override ``_build_tiles`` to choose tile count/size;
    ``__post_init__`` calls it so the tiles are registered as configclass
    fields before the scene is built.

    Tile slabs have thickness ``_TILE_THICK`` (0.01 m) and extend downward:
    top surface at ``z = 0``, bottom at ``z = -_TILE_THICK``. Objects whose
    bottoms rest at ``z = 0`` therefore sit flush on the floor. Any orbit
    camera with ``el > 0°`` stays above the floor by construction.
    """

    # No enclosed booth — disable inherited ground/walls/ceiling
    ground = None

    # Sky-like ambient — kept moderate so saturated object colours don't clip to white.
    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=500.0, color=(0.90, 0.93, 1.00)),
    )

    # Directional sun for crisp object shadows — per-env so each env's shadow map
    # is local to its camera frustum, ensuring identical shadow direction regardless
    # of env_spacing.
    sun_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SunLight",
        spawn=sim_utils.DistantLightCfg(intensity=1400.0, color=(1.00, 0.97, 0.92), angle=0.5),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=look_at_quat((2.0, -1.5, 3.5), _SCENE_CENTER),
        ),
    )

    # Hierarchy root — must precede any `{ENV_REGEX_NS}/Tiles/...` child
    tiles_root = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Tiles",
        spawn=XformCfg(),
    )

    # Default camera — tasks may override resolution via EnvCfg
    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
        ),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self._build_tiles()

    def _build_tiles(self, n: int = 8, size: float = 0.5) -> None:
        """Populate n×n checkerboard tile slabs as configclass fields.

        Args:
            n: Number of tiles along each axis.
            size: Side length of each square tile (metres).
        """
        half = n * size / 2.0
        for row in range(n):
            for col in range(n):
                dark = (row + col) % 2 == 0
                cx = -half + col * size + size / 2.0
                cy = -half + row * size + size / 2.0
                setattr(self, f"tile_{row}_{col}", AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Tiles/Tile_{row}_{col}",
                    spawn=sim_utils.CuboidCfg(
                        size=(size, size, _TILE_THICK),
                        visual_material=_TILE_DARK if dark else _TILE_LIGHT,
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(cx, cy, -_TILE_THICK / 2),
                    ),
                ))
