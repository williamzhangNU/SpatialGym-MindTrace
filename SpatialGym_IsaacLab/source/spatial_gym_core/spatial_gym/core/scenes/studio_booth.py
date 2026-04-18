"""Mid-gray studio booth scene and tiled-floor scene presets.

Suitable for tabletop object tasks.  Task-specific scenes inherit
``StudioBoothSceneCfg`` or ``TiledFloorSceneCfg`` and add their own assets
(e.g. target objects, axis bars, grid overlays).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialSceneCfg
from spatial_gym.core.utils import look_at_quat

# Object center — used for computing light orientations
_OBJECT_CENTER = (0.0, 0.0, 0.5)

# Booth geometry — large enough for 360-deg viewpoints at camera_distance <= 4.5
_BOOTH_HALF = 5.0   # walls at +/-5 m from env origin
_BOOTH_HEIGHT = 7.0  # ceiling height (camera top-down at ~4 m is well below)
_BOOTH_SIZE = _BOOTH_HALF * 2  # 10 m

# Mid-gray studio materials
_FLOOR_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.22, 0.23, 0.25), roughness=0.65, metallic=0.0,
)
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.30, 0.31, 0.33), roughness=0.80, metallic=0.0,
)

# 3-point lighting positions (target: object center)
_KEY_POS = (1.8, -1.4, 2.4)
_FILL_POS = (-1.6, 1.1, 1.9)
_RIM_POS = (-1.1, -1.8, 2.8)
_KEY_ROT = look_at_quat(_KEY_POS, _OBJECT_CENTER)
_FILL_ROT = look_at_quat(_FILL_POS, _OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, _OBJECT_CENTER)


@configclass
class StudioBoothSceneCfg(BaseSpatialSceneCfg):
    """Mid-gray studio booth with soft 3-point lighting and full 6-face enclosure.

    Each env is an isolated booth with neutral gray walls/floor/ceiling,
    large-radius soft three-point lighting, and a global ambient dome fill.
    The booth is sized so that cameras at typical distances (<=4.5 m) from
    the object center can orbit freely without being occluded by walls.
    Subclasses should add their own ``target_object`` and optional decorations.
    """

    # Override inherited ground — use per-env studio ground instead
    ground = None

    # Global ambient: weak dome fill (prevents pure-black shadows)
    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=350.0, color=(0.95, 0.96, 1.00)),
    )

    # -- Per-env 6-face enclosure --
    booth_ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), visual_material=_FLOOR_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    ceiling = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ceiling",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _BOOTH_HEIGHT)),
    )
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    right_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -_BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )
    front_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FrontWall",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, _BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )

    # Per-env soft 3-point lighting
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/KeyLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=12000.0, color=(1.00, 0.98, 0.96), radius=0.28,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_KEY_POS, rot=_KEY_ROT),
    )
    fill_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FillLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=4200.0, color=(0.92, 0.95, 1.00), radius=0.35,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_FILL_POS, rot=_FILL_ROT),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RimLight",
        spawn=sim_utils.DiskLightCfg(
            intensity=6500.0, color=(0.97, 0.98, 1.00), radius=0.18,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_RIM_POS, rot=_RIM_ROT),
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


# ---------------------------------------------------------------------------
# Checkerboard tile materials
# ---------------------------------------------------------------------------

_TILE_DARK = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.12, 0.12, 0.14), roughness=0.70, metallic=0.0,
)
_TILE_LIGHT = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.82, 0.82, 0.78), roughness=0.60, metallic=0.0,
)

_TILE_THICK = 0.01  # tile slab thickness; top surface sits at z = _TILE_THICK


@configclass
class TiledFloorSceneCfg(BaseSpatialSceneCfg):
    """Open-sky scene with a procedural checkerboard tile floor.

    Suitable for orbital-camera tasks (no enclosing walls).  Subclasses
    override ``_build_tiles`` to choose tile count and size; ``__post_init__``
    calls ``_build_tiles()`` so the tiles are registered as configclass fields
    before the scene is built.

    Tile slabs have thickness ``_TILE_THICK`` (0.01 m), so their top surface
    sits at z = 0.01 m.  Cameras must stay above this height — use
    ``MIN_ELEVATION_DEG >= 30°`` with a typical orbit radius to guarantee it.
    """

    # No enclosed booth — disable inherited ground/walls/ceiling
    ground = None

    # Bright sky-like ambient
    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=900.0, color=(0.90, 0.93, 1.00)),
    )

    # Directional sun for crisp object shadows
    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, color=(1.00, 0.97, 0.92), angle=0.5),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=look_at_quat((2.0, -1.5, 3.5), _OBJECT_CENTER),
        ),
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
                    prim_path=f"{{ENV_REGEX_NS}}/Tile_{row}_{col}",
                    spawn=sim_utils.CuboidCfg(
                        size=(size, size, _TILE_THICK),
                        visual_material=_TILE_DARK if dark else _TILE_LIGHT,
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(cx, cy, _TILE_THICK / 2),
                    ),
                ))
