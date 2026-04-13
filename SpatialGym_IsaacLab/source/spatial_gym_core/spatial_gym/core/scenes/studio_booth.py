"""Mid-gray studio booth scene with soft 3-point lighting.

``StudioBoothSceneCfg`` is the default mid-gray studio. Additional presets
(``StudioBrightSceneCfg``, ``GallerySceneCfg``, etc.) each inherit
``BaseSpatialSceneCfg`` independently. Task-specific scenes inherit any
preset and add their own assets (e.g. ``target_object``, axis bars).

Example::

    @configclass
    class MyTaskSceneCfg(GallerySceneCfg):
        target_object = RigidObjectCfg(...)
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

# 3-point lighting positions (target: object center)
_KEY_POS = (1.8, -1.4, 2.4)
_FILL_POS = (-1.6, 1.1, 1.9)
_RIM_POS = (-1.1, -1.8, 2.8)
_KEY_ROT = look_at_quat(_KEY_POS, _OBJECT_CENTER)
_FILL_ROT = look_at_quat(_FILL_POS, _OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, _OBJECT_CENTER)

# Clean white studio — overhead + front-fill positions
_OVERHEAD_POS = (0.0, -0.5, 4.0)
_OVERHEAD_ROT = look_at_quat(_OVERHEAD_POS, _OBJECT_CENTER)
_FRONT_POS = (0.0, -2.5, 1.5)
_FRONT_ROT = look_at_quat(_FRONT_POS, _OBJECT_CENTER)

# Mid-gray studio materials
_FLOOR_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.22, 0.23, 0.25), roughness=0.65, metallic=0.0,
)
_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.30, 0.31, 0.33), roughness=0.80, metallic=0.0,
)

# -- Default camera (shared by all presets) --
_DEFAULT_CAMERA = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/camera",
    offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
    width=1024, height=1024, data_types=["rgb"],
)


# ============================================================================
# Helpers for building scene fields
# ============================================================================

def _floor_cfg(color: tuple, roughness: float, metallic: float = 0.0) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color, roughness=roughness, metallic=metallic,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


def _wall_cfg(name: str, pos: tuple, size: tuple, color: tuple, roughness: float) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=size,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color, roughness=roughness, metallic=0.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def _ceiling_cfg(color: tuple, roughness: float) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ceiling",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color, roughness=roughness, metallic=0.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _BOOTH_HEIGHT)),
    )


def _dome_cfg(intensity: float = 350.0, color: tuple = (0.95, 0.96, 1.00)) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=intensity, color=color),
    )


def _light_cfg(
    name: str, pos: tuple, rot: tuple,
    intensity: float, color: tuple, radius: float,
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.DiskLightCfg(intensity=intensity, color=color, radius=radius),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
    )


def _walls_4(color: tuple, roughness: float) -> dict[str, AssetBaseCfg]:
    """Return 4-wall enclosure fields as a dict (for readability in presets)."""
    h = _BOOTH_HEIGHT
    return {
        "left_wall":  _wall_cfg("LeftWall",  (-_BOOTH_HALF, 0.0, h / 2), (0.03, _BOOTH_SIZE, h), color, roughness),
        "right_wall": _wall_cfg("RightWall", (_BOOTH_HALF, 0.0, h / 2),  (0.03, _BOOTH_SIZE, h), color, roughness),
        "back_wall":  _wall_cfg("BackWall",  (0.0, -_BOOTH_HALF, h / 2), (_BOOTH_SIZE, 0.03, h), color, roughness),
        "front_wall": _wall_cfg("FrontWall", (0.0, _BOOTH_HALF, h / 2),  (_BOOTH_SIZE, 0.03, h), color, roughness),
    }


# ============================================================================
# Original StudioBoothSceneCfg (unchanged)
# ============================================================================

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


# ============================================================================
# Presets (each inherits BaseSpatialSceneCfg independently)
# ============================================================================

@configclass
class StudioBrightSceneCfg(BaseSpatialSceneCfg):
    """Warm bright studio — cream walls, light wood floor."""

    ground = None
    dome_light = _dome_cfg(400.0, (0.96, 0.96, 1.00))
    booth_ground = _floor_cfg((0.82, 0.72, 0.58), roughness=0.50)
    ceiling = _ceiling_cfg((0.96, 0.95, 0.93), roughness=0.75)
    left_wall = _walls_4((0.93, 0.92, 0.89), 0.75)["left_wall"]
    right_wall = _walls_4((0.93, 0.92, 0.89), 0.75)["right_wall"]
    back_wall = _walls_4((0.93, 0.92, 0.89), 0.75)["back_wall"]
    front_wall = _walls_4((0.93, 0.92, 0.89), 0.75)["front_wall"]
    key_light = _light_cfg("KeyLight", _KEY_POS, _KEY_ROT, 14000.0, (1.00, 0.97, 0.93), 0.28)
    fill_light = _light_cfg("FillLight", _FILL_POS, _FILL_ROT, 5000.0, (0.92, 0.95, 1.00), 0.35)
    rim_light = _light_cfg("RimLight", _RIM_POS, _RIM_ROT, 7000.0, (0.97, 0.98, 1.00), 0.18)
    camera: TiledCameraCfg = _DEFAULT_CAMERA


@configclass
class StudioDarkSceneCfg(BaseSpatialSceneCfg):
    """Dark cinematic studio — charcoal floor, dark gray walls, dramatic lighting."""

    ground = None
    dome_light = _dome_cfg(150.0, (0.85, 0.88, 1.00))
    booth_ground = _floor_cfg((0.12, 0.12, 0.14), roughness=0.55)
    ceiling = _ceiling_cfg((0.10, 0.10, 0.12), roughness=0.80)
    left_wall = _walls_4((0.18, 0.18, 0.20), 0.70)["left_wall"]
    right_wall = _walls_4((0.18, 0.18, 0.20), 0.70)["right_wall"]
    back_wall = _walls_4((0.18, 0.18, 0.20), 0.70)["back_wall"]
    front_wall = _walls_4((0.18, 0.18, 0.20), 0.70)["front_wall"]
    key_light = _light_cfg("KeyLight", _KEY_POS, _KEY_ROT, 15000.0, (1.00, 0.95, 0.90), 0.28)
    fill_light = _light_cfg("FillLight", _FILL_POS, _FILL_ROT, 2500.0, (0.92, 0.95, 1.00), 0.35)
    rim_light = _light_cfg("RimLight", _RIM_POS, _RIM_ROT, 8000.0, (0.90, 0.93, 1.00), 0.18)
    camera: TiledCameraCfg = _DEFAULT_CAMERA


@configclass
class GallerySceneCfg(BaseSpatialSceneCfg):
    """Clean white studio — seamless white walls/floor, soft overhead lighting."""

    ground = None
    # Bright white ambient — fills all shadows, pairs with overhead key
    dome_light = _dome_cfg(2200.0, (1.00, 1.00, 1.00))
    # Pure white floor, slight roughness to keep reflection soft (no harsh specular blobs)
    booth_ground = _floor_cfg((0.96, 0.96, 0.96), roughness=0.14, metallic=0.16)
    ceiling = _ceiling_cfg((1.00, 1.00, 1.00), roughness=0.90)
    left_wall = _walls_4((0.98, 0.98, 0.98), 0.85)["left_wall"]
    right_wall = _walls_4((0.98, 0.98, 0.98), 0.85)["right_wall"]
    back_wall = _walls_4((0.98, 0.98, 0.98), 0.85)["back_wall"]
    front_wall = _walls_4((0.98, 0.98, 0.98), 0.85)["front_wall"]
    # Large soft overhead light — creates the characteristic top-glow on back wall
    key_light = _light_cfg("KeyLight", _OVERHEAD_POS, _OVERHEAD_ROT, 22000.0, (1.00, 1.00, 1.00), 1.5)
    camera: TiledCameraCfg = _DEFAULT_CAMERA


@configclass
class WorkshopSceneCfg(BaseSpatialSceneCfg):
    """Industrial workshop — concrete floor, brick walls, open front, no ceiling."""

    ground = None
    dome_light = _dome_cfg(250.0, (0.95, 0.96, 1.00))
    booth_ground = _floor_cfg((0.45, 0.43, 0.40), roughness=0.85)
    left_wall = _walls_4((0.55, 0.35, 0.28), 0.90)["left_wall"]
    right_wall = _walls_4((0.55, 0.35, 0.28), 0.90)["right_wall"]
    back_wall = _walls_4((0.55, 0.35, 0.28), 0.90)["back_wall"]
    key_light = _light_cfg("KeyLight", _KEY_POS, _KEY_ROT, 16000.0, (1.00, 0.95, 0.88), 0.28)
    fill_light = _light_cfg("FillLight", _FILL_POS, _FILL_ROT, 3000.0, (0.92, 0.95, 1.00), 0.35)
    rim_light = _light_cfg("RimLight", _RIM_POS, _RIM_ROT, 9000.0, (0.97, 0.98, 1.00), 0.18)
    camera: TiledCameraCfg = _DEFAULT_CAMERA


@configclass
class MinimalSceneCfg(BaseSpatialSceneCfg):
    """Minimal — ground plane only, no walls or ceiling."""

    ground = None
    dome_light = _dome_cfg(350.0, (0.95, 0.96, 1.00))
    booth_ground = _floor_cfg((0.60, 0.60, 0.62), roughness=0.65)
    key_light = _light_cfg("KeyLight", _KEY_POS, _KEY_ROT, 12000.0, (1.00, 0.98, 0.96), 0.28)
    fill_light = _light_cfg("FillLight", _FILL_POS, _FILL_ROT, 4200.0, (0.92, 0.95, 1.00), 0.35)
    rim_light = _light_cfg("RimLight", _RIM_POS, _RIM_ROT, 6500.0, (0.97, 0.98, 1.00), 0.18)
    camera: TiledCameraCfg = _DEFAULT_CAMERA


@configclass
class CheckerboardSceneCfg(BaseSpatialSceneCfg):
    """Checkerboard ground — Isaac Sim default grid plane, cool lighting with directional shadows."""

    # Dark blue checkerboard — Isaac Sim default grid plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(color=(0.03, 0.06, 0.16)),
    )

    # Very low ambient — deep shadows
    dome_light = _dome_cfg(20.0, (0.60, 0.65, 1.00))

    # Strong distant light for hard directional shadows
    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=3500.0, color=(1.00, 0.98, 0.95), angle=0.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=look_at_quat((2.0, -1.5, 3.5), _OBJECT_CENTER),
        ),
    )

    # Strong key + rim to make objects bright; very low fill preserves shadow depth
    key_light = _light_cfg("KeyLight", _KEY_POS, _KEY_ROT, 18000.0, (1.00, 0.99, 0.97), 0.20)
    fill_light = _light_cfg("FillLight", _FILL_POS, _FILL_ROT, 800.0, (0.80, 0.85, 1.00), 0.30)
    rim_light = _light_cfg("RimLight", _RIM_POS, _RIM_ROT, 9000.0, (0.95, 0.97, 1.00), 0.15)

    camera: TiledCameraCfg = _DEFAULT_CAMERA
