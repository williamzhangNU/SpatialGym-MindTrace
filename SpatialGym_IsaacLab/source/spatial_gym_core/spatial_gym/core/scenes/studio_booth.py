"""Mid-gray studio booth scene — enclosed 6-face booth with 3-point lighting.

Suitable for tabletop object tasks.  Task-specific scenes inherit
``StudioBoothSceneCfg`` and add their own assets (e.g. target objects).

All booth/light assets are ``AssetBaseCfg`` with no ``rigid_props`` or
``collision_props`` — pure visual, static, no collider overhead.
Per-env static decorations are grouped under ``{ENV_REGEX_NS}/Booth`` and
``{ENV_REGEX_NS}/Lights`` for a clean USD stage layout.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from spatial_gym.core import BaseSpatialSceneCfg
from spatial_gym.core.utils import XformCfg, look_at_quat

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

    # Hierarchy roots — must precede any `{ENV_REGEX_NS}/<Name>/...` child
    booth_root = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Booth",
        spawn=XformCfg(),
    )
    lights_root = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights",
        spawn=XformCfg(),
    )

    # -- Per-env 6-face enclosure (grouped under Booth/) --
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

    # -- Per-env soft 3-point lighting (grouped under Lights/) --
    key_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Key",
        spawn=sim_utils.DiskLightCfg(
            intensity=12000.0, color=(1.00, 0.98, 0.96), radius=0.28,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_KEY_POS, rot=_KEY_ROT),
    )
    fill_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Fill",
        spawn=sim_utils.DiskLightCfg(
            intensity=4200.0, color=(0.92, 0.95, 1.00), radius=0.35,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_FILL_POS, rot=_FILL_ROT),
    )
    rim_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Lights/Rim",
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
