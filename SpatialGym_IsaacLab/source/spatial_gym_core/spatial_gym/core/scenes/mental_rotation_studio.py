"""Scene for the Mental Rotation task.

A dark studio booth: matte near-black walls and ceiling, a grid-textured
floor, a low compass-style pedestal at the centre, and a single soft top
light that casts a directional shadow under the target object.
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialSceneCfg
from spatial_gym.core.utils import XformCfg, look_at_quat

_ASSETS = Path(__file__).parents[5] / "assets" / "data" / "figural" / "mental_rotation_studio"
_PEDESTAL_USD = str(_ASSETS / "pedestal_room.usd")
_FLOOR_USD = str(_ASSETS / "floor_grid.usd")

_OBJECT_CENTER = (0.0, 0.0, 0.0)

_BOOTH_HALF = 5.0
_BOOTH_HEIGHT = 7.0
_BOOTH_SIZE = _BOOTH_HALF * 2

_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.05, 0.05, 0.06), roughness=0.95, metallic=0.0,
)

_TOP_POS = (0.0, 0.0, 3.0)
_TOP_ROT = look_at_quat(_TOP_POS, _OBJECT_CENTER)


@configclass
class MentalRotationStudioSceneCfg(BaseSpatialSceneCfg):
    """Dark studio booth with a compass pedestal for the Mental Rotation task.

    Booth: 6-face enclosure (10x10x7 m) with matte near-black walls/ceiling
    and a grid-textured floor. Pedestal (radius 1 m) carries 12 white tick
    marks at every 30 degrees and a thin brass rim. Lighting is a soft
    overhead disc light plus a dim cool dome for ambient fill.
    """

    ground = None

    dome_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(intensity=5000.0, color=(0.85, 0.88, 1.00)),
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

    top_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Top",
        spawn=sim_utils.DiskLightCfg(intensity=360000.0, color=(1.00, 0.97, 0.90), radius=0.3),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_TOP_POS, rot=_TOP_ROT),
    )

    camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), convention="world"),
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
        width=1024,
        height=1024,
        data_types=["rgb"],
    )
