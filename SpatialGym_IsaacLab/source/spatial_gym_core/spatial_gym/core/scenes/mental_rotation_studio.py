"""Scene for the Mental Rotation task.

A dark studio booth: matte near-black walls and ceiling, a matte grey
floor, a round-table display base at the centre, a soft warm overhead
key (its shadow falls centered on the base), and a cool corner rim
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

# Display base — round table at scene center. Each value is the table-top z (m).
# Switch ``_ACTIVE`` to swap; ``OBJECT_CENTER``/``CAMERA_EYE`` follow so the
# object always floats ``_OBJECT_CLEARANCE`` above the selected table.
_TABLES: dict[str, float] = {
    "base_kujiale0003_table0008": 1.25,  # white round (active)
    "base_kujiale0003_table0007": 0.92,  # white round
    "base_kujiale0003_table0009": 1.35,  # wood round
    "base_kujiale0035_table0002": 1.21,  # grey round
    "pedestal_room":              1.65,  # original compass pedestal
}
_ACTIVE = "base_kujiale0003_table0008"
_OBJECT_CLEARANCE = 0.40

_DISPLAY_BASE_USD = str(_ASSETS / "table_bases" / f"{_ACTIVE}.usd")

# World-frame geometry — re-exported by figural.mental_rotation.constants.
OBJECT_CENTER: tuple[float, float, float] = (0.0, 0.0, _TABLES[_ACTIVE] + _OBJECT_CLEARANCE)
CAMERA_EYE: tuple[float, float, float] = (-4.7, 0.0, OBJECT_CENTER[2])

_BOOTH_HALF = 5.0
_BOOTH_HEIGHT = 7.0
_BOOTH_SIZE = _BOOTH_HALF * 2

_WALL_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.05, 0.05, 0.06), roughness=0.95, metallic=0.0,
)
# Matte grey floor — catches the key light evenly and lifts the booth. A
# tiled-grid alternative is kept at ``floor_grid.usd`` for a textured floor.
_FLOOR_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.13, 0.13, 0.14), roughness=0.90, metallic=0.0,
)

# Key is directly overhead → single shadow centered on the base.
# Rim sits high in a back corner → its shadow lands on the floor off-base.
_KEY_POS = (0.0, 0.0, 4.5)
_RIM_POS = (3.0, 2.5, 4.5)
_KEY_ROT = look_at_quat(_KEY_POS, OBJECT_CENTER)
_RIM_ROT = look_at_quat(_RIM_POS, OBJECT_CENTER)


@configclass
class MentalRotationStudioSceneCfg(BaseSpatialSceneCfg):
    """Dark studio booth with a round-table display base for the Mental Rotation task.

    Booth: 6-face enclosure (10x10x7 m) with matte near-black walls/ceiling
    and a matte grey floor. The display base is a round table (radius
    1.25 m), swappable via ``_DISPLAY_BASE_USD`` (see the options listed
    there). Lighting is a warm overhead key (single centered shadow on the
    base) + a cool corner rim for silhouette separation + a faint cool dome
    for ambient lift.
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
        spawn=sim_utils.CuboidCfg(
            size=(_BOOTH_SIZE, _BOOTH_SIZE, 0.02), visual_material=_FLOOR_MATERIAL,
        ),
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
        spawn=sim_utils.UsdFileCfg(usd_path=_DISPLAY_BASE_USD),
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
        # width/height are placeholders — BaseSpatialEnv overwrites them at
        # runtime from cfg.camera_width / cfg.camera_height.
        width=1024,
        height=1024,
        data_types=["rgb"],
    )
