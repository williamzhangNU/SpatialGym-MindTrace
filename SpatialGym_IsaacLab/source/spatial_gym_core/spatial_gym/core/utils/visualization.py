"""Visualization utilities — axis bar configs and debug arrow markers."""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

# Axis definitions: (name, color)
AXIS_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),       # red
    "y": (0.0, 0.35, 1.0),      # blue
    "z": (1.0, 0.95, 0.0),      # yellow
}

# Unit quaternions (w,x,y,z) rotating the +X arrow to each axis direction.
_AXIS_QUATS = torch.stack([
    quat_from_angle_axis(torch.tensor(0.0), torch.tensor([0.0, 0.0, 1.0])),            # +X: identity
    quat_from_angle_axis(torch.tensor(math.pi / 2), torch.tensor([0.0, 0.0, 1.0])),    # +Y: +90° around Z
    quat_from_angle_axis(torch.tensor(-math.pi / 2), torch.tensor([0.0, 1.0, 0.0])),   # +Z: -90° around Y
])


# ---------------------------------------------------------------------------
# Scene-cfg helpers (called at class-definition time, pure CPU)
# ---------------------------------------------------------------------------

def make_axis_bar_cfg(
    axis: str,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bar_length: float = 0.5,
    bar_thickness: float = 0.02,
) -> AssetBaseCfg:
    """Create a static colored cuboid for an axis reference bar.

    The bar is an ``AssetBaseCfg`` (not RigidObjectCfg), so it stays
    fixed in the scene regardless of any object rotations.

    Args:
        axis: One of ``"x"``, ``"y"``, ``"z"``.
        center: Origin of the axis frame in local env coordinates.
        bar_length: Length of the bar in meters.
        bar_thickness: Cross-section thickness.

    Returns:
        ``AssetBaseCfg`` ready for use as a scene-cfg field default.
    """
    color = AXIS_COLORS[axis]
    idx = {"x": 0, "y": 1, "z": 2}[axis]

    size = [bar_thickness, bar_thickness, bar_thickness]
    size[idx] = bar_length

    offset = [0.0, 0.0, 0.0]
    offset[idx] = bar_length / 2

    pos = tuple(c + o for c, o in zip(center, offset))

    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/axis_" + axis,
        spawn=sim_utils.CuboidCfg(
            size=tuple(size),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


# ---------------------------------------------------------------------------
# Runtime debug markers (arrow overlays)
# ---------------------------------------------------------------------------

def create_axes_markers(
    prim_path: str = "/Visuals/AxisMarkers",
    arrow_length: float = 0.4,
) -> VisualizationMarkers:
    """Create XYZ axis arrow markers for debug visualization.

    Args:
        prim_path: USD prim path for the marker visualization.
        arrow_length: Length of each arrow shaft in meters.

    Returns:
        A ``VisualizationMarkers`` instance with x/y/z arrow markers.
    """
    radius = arrow_length * 0.12
    markers = {}
    for name, color in AXIS_COLORS.items():
        markers[name] = sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
            scale=(radius, radius, arrow_length),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                emissive_color=tuple(min(1.0, c * 0.35 + 0.2) for c in color),
                metallic=0.0,
                roughness=0.15,
            ),
        )
    return VisualizationMarkers(cfg=VisualizationMarkersCfg(prim_path=prim_path, markers=markers))


def compute_axes_poses(
    position: torch.Tensor,
    arrow_length: float = 0.4,
    orientation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world-frame poses for XYZ axis arrows.

    By default, arrows are world-aligned (identity orientation).
    Pass ``orientation`` to show an object's local frame instead.

    Args:
        position: Positions, shape ``(3,)`` or ``(N, 3)``.
        arrow_length: Arrow shaft length in meters.
        orientation: Optional (w,x,y,z) quaternion, shape ``(4,)`` or ``(N, 4)``.
            Defaults to identity (world-frame axes).

    Returns:
        Tuple of ``(translations, quaternions, marker_indices)``
        with shapes ``(N*3, 3)``, ``(N*3, 4)``, ``(N*3,)`` respectively.
    """
    if position.dim() == 1:
        position = position.unsqueeze(0)

    n = position.shape[0]
    device = position.device

    if orientation is None:
        orientation = torch.zeros(n, 4, device=device)
        orientation[:, 0] = 1.0  # identity wxyz

    if orientation.dim() == 1:
        orientation = orientation.unsqueeze(0)

    half = arrow_length / 2.0
    local_offsets = torch.tensor([
        [half, 0.0, 0.0],
        [0.0, half, 0.0],
        [0.0, 0.0, half],
    ], device=device)

    # Expand for N positions × 3 axes
    offsets = local_offsets.unsqueeze(0).expand(n, -1, -1)          # (N, 3, 3)
    ori_exp = orientation.unsqueeze(1).expand(-1, 3, -1)            # (N, 3, 4)

    world_offsets = quat_apply(
        ori_exp.reshape(-1, 4), offsets.reshape(-1, 3),
    ).reshape(n, 3, 3)

    translations = (position.unsqueeze(1) + world_offsets).reshape(-1, 3)

    axis_quats = _AXIS_QUATS.to(device).unsqueeze(0).expand(n, -1, -1)
    quats = quat_mul(
        ori_exp.reshape(-1, 4), axis_quats.reshape(-1, 4),
    ).reshape(-1, 4)

    indices = torch.arange(3, device=device, dtype=torch.int32).repeat(n)

    return translations, quats, indices
