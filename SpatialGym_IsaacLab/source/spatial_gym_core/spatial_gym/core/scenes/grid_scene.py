"""Grid scene — studio booth extended with grid overlay for placement tasks.

Adds a visible grid, staging area, and a north-pointing arrow marker.
All added assets are ``AssetBaseCfg`` with no ``rigid_props`` or
``collision_props`` — pure visual, static, no collider overhead.  Grid
decorations are grouped under ``{ENV_REGEX_NS}/Grid`` for a clean USD stage.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from spatial_gym.core.utils import XformCfg

from .studio_booth import StudioBoothSceneCfg

# Materials
_GRID_TABLE_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.90, 0.90, 0.88), roughness=0.60, metallic=0.0,
)
_GRID_LINE_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.10, 0.10, 0.12), roughness=0.90, metallic=0.0,
)
_STAGING_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.60, 0.68, 0.78), roughness=0.65, metallic=0.0,
)
_ARROW_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.88, 0.22, 0.18), roughness=0.45, metallic=0.0,
)

# Geometry constants
_LINE_THICKNESS = 0.003  # 3 mm (slightly thicker for visibility)
_LINE_HEIGHT = 0.0015    # 1.5 mm above table top
_TABLE_THICKNESS = 0.004  # 4 mm — must match TABLE_HEIGHT in task constants

# Grid parameters (7×7 grid, 10 cm cells)
_GRID_SIZE = 7
_CELL_SIZE = 0.10


@configclass
class GridSceneCfg(StudioBoothSceneCfg):
    """Studio booth with a 7x7 grid overlay, staging area, and north arrow.

    Grid assets are built in ``__post_init__`` from module-level constants.
    The inherited booth ground is shifted so its top surface sits at ``z=0``,
    which prevents the thin grid table and lines from being buried in the floor.
    All grid assets use ``{ENV_REGEX_NS}`` and are therefore cloned per-env.
    """

    # Hierarchy root — must precede any `{ENV_REGEX_NS}/Grid/...` child
    grid_root = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Grid",
        spawn=XformCfg(),
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self._sink_booth_ground()
        self._build_grid_assets()

    def _sink_booth_ground(self) -> None:
        """Push the inherited booth ground down so its top surface is at z=0."""
        # Parent booth_ground is a 0.02 m-thick slab centred at z=0 (top at 0.01).
        # Lower it by half its thickness so the top surface coincides with z=0,
        # giving thin overlays (grid table, lines) a clean surface to sit on.
        self.booth_ground.init_state = AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, -0.01),
        )

    def _build_grid_assets(self) -> None:
        """Populate grid table, grid lines, staging area, and north arrow."""
        gs = _GRID_SIZE
        cs = _CELL_SIZE
        half = gs * cs / 2.0  # 0.35 m for 7x7
        grid_extent = gs * cs  # 0.70 m
        table_margin = 0.015  # 1.5 cm padding around grid

        # -- Grid table surface (sits on the booth floor, top at TABLE_HEIGHT) --
        self.grid_table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Grid/Table",
            spawn=sim_utils.CuboidCfg(
                size=(grid_extent + table_margin * 2,
                      grid_extent + table_margin * 2,
                      _TABLE_THICKNESS),
                visual_material=_GRID_TABLE_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, 0.0, _TABLE_THICKNESS / 2),
            ),
        )

        # -- Grid lines (horizontal rows = constant y, vertical cols = constant x) --
        line_z = _TABLE_THICKNESS + _LINE_HEIGHT / 2
        for i in range(gs + 1):
            y = -half + i * cs
            setattr(self, f"grid_h_{i}", AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Grid/H{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(grid_extent, _LINE_THICKNESS, _LINE_HEIGHT),
                    visual_material=_GRID_LINE_MATERIAL,
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, y, line_z)),
            ))

        for i in range(gs + 1):
            x = -half + i * cs
            setattr(self, f"grid_v_{i}", AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Grid/V{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(_LINE_THICKNESS, grid_extent, _LINE_HEIGHT),
                    visual_material=_GRID_LINE_MATERIAL,
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(x, 0.0, line_z)),
            ))

        # -- Staging area (south of grid, where targets start) --
        staging_depth = cs * 2.0
        staging_y = -half - staging_depth / 2 - 0.01  # small gap from grid
        self.staging_area = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Grid/StagingArea",
            spawn=sim_utils.CuboidCfg(
                size=(grid_extent, staging_depth, _TABLE_THICKNESS),
                visual_material=_STAGING_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, staging_y, _TABLE_THICKNESS / 2),
            ),
        )

        # -- North direction arrow (shaft + cone head, pointing +Y) --
        # Cone/Cylinder default axis is +Z, so rotate -90° about X to aim +Y.
        # Quaternion (w, x, y, z) for Rx(-90°):
        c = math.cos(-math.pi / 4)
        s = math.sin(-math.pi / 4)
        aim_north_quat = (c, s, 0.0, 0.0)

        shaft_length = cs * 0.9
        shaft_radius = 0.010
        head_length = cs * 0.5
        head_radius = 0.022

        shaft_center_y = half + 0.02 + shaft_length / 2
        shaft_z = _TABLE_THICKNESS + shaft_radius
        self.north_arrow_shaft = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Grid/NorthArrowShaft",
            spawn=sim_utils.CylinderCfg(
                radius=shaft_radius,
                height=shaft_length,
                visual_material=_ARROW_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, shaft_center_y, shaft_z),
                rot=aim_north_quat,
            ),
        )

        head_center_y = shaft_center_y + shaft_length / 2 + head_length / 2
        self.north_arrow_head = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Grid/NorthArrowHead",
            spawn=sim_utils.ConeCfg(
                radius=head_radius,
                height=head_length,
                visual_material=_ARROW_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, head_center_y, shaft_z),
                rot=aim_north_quat,
            ),
        )
