"""Scene for the Mental Rotation task.

A dark studio booth: matte near-black walls and ceiling, a grid-textured
floor, a low compass-style pedestal at the centre, a soft warm overhead
key (its shadow falls centered on the pedestal), and a cool corner rim
to separate the object silhouette from the dark back wall.

Exports :data:`OBJECT_CENTER` and :data:`CAMERA_EYE`
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialSceneCfg
from spatial_gym.core.utils import XformCfg, look_at_quat

_ASSETS = Path(__file__).parents[5] / "assets" / "scenes" / "mental_rotation_studio"
_PEDESTAL_USD = str(_ASSETS / "pedestal_room.usd")
_FLOOR_USD = str(_ASSETS / "floor_grid.usd")

# World-frame geometry — re-exported by figural.mental_rotation.constants.
OBJECT_CENTER: tuple[float, float, float] = (0.0, 0.0, 1.2)
CAMERA_EYE: tuple[float, float, float] = (-4.0, 0.0, 1.2)

_BOOTH_HALF = 5.0
_BOOTH_HEIGHT = 7.0
_BOOTH_SIZE = _BOOTH_HALF * 2

_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.05, 0.05, 0.06), roughness=0.95, metallic=0.0,
)

# Key is directly overhead → single shadow centered on the pedestal.
# Rim sits high in a back corner → its shadow lands on the floor off-pedestal.
_KEY_POS = (0.0, 0.0, 4.5)
_RIM_POS = (3.0, 2.5, 4.5)
_KEY_ROT = look_at_quat(_KEY_POS, OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, OBJECT_CENTER)


@configclass
class MentalRotationStudioSceneCfg(BaseSpatialSceneCfg):
    """Dark studio booth with a compass pedestal for the Mental Rotation task.

    Booth: 6-face enclosure (10x10x7 m) with matte near-black walls/ceiling
    and a grid-textured floor. Pedestal (radius 1 m) carries 12 white tick
    marks at every 30 degrees and a thin brass rim. Lighting is a warm
    overhead key (single centered shadow on the pedestal) + a cool corner
    rim for silhouette separation + a faint cool dome for ambient lift.
    """

    ground = None

    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=600.0, color=(0.85, 0.90, 1.00)),
    )

    booth_root = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Booth", spawn=XformCfg())
    lights_root = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Lights", spawn=XformCfg())

    booth_ground = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/Ground",
        spawn=sim_utils.UsdFileCfg(usd_path=_FLOOR_USD),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    ceiling = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/Ceiling",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _BOOTH_HEIGHT)),
    )
    left_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/LeftWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    right_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/RightWall",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, _BOOTH_SIZE, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(_BOOTH_HALF, 0.0, _BOOTH_HEIGHT / 2)),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/BackWall",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -_BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )
    front_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/FrontWall",
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, 0.03, _BOOTH_HEIGHT), visual_material=_WALL_MATERIAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, _BOOTH_HALF, _BOOTH_HEIGHT / 2)),
    )

    display_base = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth/DisplayBase",
        spawn=sim_utils.UsdFileCfg(usd_path=_PEDESTAL_USD),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Key",
        spawn=sim_utils.DiskLightCfg(
            intensity=200000.0, color=(1.00, 0.92, 0.78), radius=0.70,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_KEY_POS, rot=_KEY_ROT),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Rim",
        spawn=sim_utils.DiskLightCfg(
            intensity=35000.0, color=(0.83, 0.91, 1.00), radius=0.22,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_RIM_POS, rot=_RIM_ROT),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )
