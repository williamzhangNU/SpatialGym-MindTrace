"""Grid scene — studio booth extended with grid overlay for placement tasks.

Adds a visible grid, staging area, and north direction marker.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from .studio_booth import StudioBoothSceneCfg

# Grid surface materials
_GRID_TABLE_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.82, 0.84, 0.82), roughness=0.70, metallic=0.0,
)
_GRID_LINE_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.12, 0.12, 0.12), roughness=0.90, metallic=0.0,
)
_STAGING_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.72, 0.73, 0.76), roughness=0.70, metallic=0.0,
)
_NORTH_MARKER_MATERIAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.85, 0.25, 0.20), roughness=0.50, metallic=0.0,
)

# Grid geometry constants
_LINE_THICKNESS = 0.002  # 2 mm
_LINE_HEIGHT = 0.001     # 1 mm (sits on table surface)
_TABLE_THICKNESS = 0.004  # 4 mm — must match TABLE_HEIGHT in task constants

# Grid parameters (7×7 grid, 10 cm cells)
_GRID_SIZE = 7
_CELL_SIZE = 0.10


@configclass
class GridSceneCfg(StudioBoothSceneCfg):
    """Studio booth with a 7x7 grid overlay, staging area, and north marker.

    Grid assets are built in ``__post_init__`` from module-level constants.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self._build_grid_assets()

    def _build_grid_assets(self) -> None:
        """Populate grid table, grid lines, staging area, and north marker."""
        gs = _GRID_SIZE
        cs = _CELL_SIZE
        half = gs * cs / 2.0  # 0.35 m for 7x7
        grid_extent = gs * cs  # 0.70 m
        table_margin = 0.01  # 1 cm padding around grid

        # -- Grid table surface (light colour, sits just above booth ground) --
        self.grid_table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/GridTable",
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

        # -- Grid lines (horizontal = E-W, vertical = N-S) --
        for i in range(gs + 1):
            y = -half + i * cs
            setattr(self, f"grid_h_{i}", AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/GridH{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(grid_extent, _LINE_THICKNESS, _LINE_HEIGHT),
                    visual_material=_GRID_LINE_MATERIAL,
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(0.0, y, _TABLE_THICKNESS + _LINE_HEIGHT / 2),
                ),
            ))

        for i in range(gs + 1):
            x = -half + i * cs
            setattr(self, f"grid_v_{i}", AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/GridV{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(_LINE_THICKNESS, grid_extent, _LINE_HEIGHT),
                    visual_material=_GRID_LINE_MATERIAL,
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(x, 0.0, _TABLE_THICKNESS + _LINE_HEIGHT / 2),
                ),
            ))

        # -- Staging area (south of grid, where targets start) --
        staging_height = cs * 2.0
        staging_y = -half - staging_height / 2 - 0.005  # small gap from grid
        self.staging_area = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/StagingArea",
            spawn=sim_utils.CuboidCfg(
                size=(grid_extent, staging_height, _TABLE_THICKNESS),
                visual_material=_STAGING_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, staging_y, _TABLE_THICKNESS / 2),
            ),
        )

        # -- North direction marker (small red cuboid north of grid) --
        marker_size = cs * 0.5
        marker_y = half + cs * 0.6
        self.north_marker = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/NorthMarker",
            spawn=sim_utils.CuboidCfg(
                size=(marker_size, marker_size * 0.4, marker_size * 0.4),
                visual_material=_NORTH_MARKER_MATERIAL,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, marker_y, _TABLE_THICKNESS + marker_size * 0.2),
            ),
        )
