"""Visualization utilities — coordinate-axes markers for debugging."""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# Axis definitions: (name, color)
AXIS_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),       # red
    "y": (0.0, 0.35, 1.0),      # blue
    "z": (1.0, 0.95, 0.0),      # yellow
}

# Unit quaternions (w,x,y,z) rotating the +X arrow to each axis direction.
_AXIS_QUATS = torch.tensor([
    [1.0,   0.0,   0.0,   0.0],    # +X: identity
    [0.707, 0.0,   0.0,   0.707],  # +Y: +90° around Z
    [0.707, 0.0,  -0.707, 0.0],    # +Z: -90° around Y
])

_MARKER_INDICES = torch.tensor([0, 1, 2], dtype=torch.int32)


def _make_arrow_cfg(color: tuple[float, float, float], length: float) -> sim_utils.UsdFileCfg:
    """Build a colored arrow marker config."""
    radius = length * 0.12
    return sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
        scale=(radius, radius, length),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            emissive_color=tuple(min(1.0, c * 0.35 + 0.2) for c in color),
            metallic=0.0,
            roughness=0.15,
        ),
    )


def create_axes_markers(
    prim_path: str = "/Visuals/AxisMarkers",
    arrow_length: float = 0.4,
) -> VisualizationMarkers:
    """Create XYZ axis arrow markers.

    Args:
        prim_path: USD prim path for the marker visualization.
        arrow_length: Length of each arrow shaft in meters.

    Returns:
        A ``VisualizationMarkers`` instance with x/y/z arrow markers.
    """
    cfg = VisualizationMarkersCfg(
        prim_path=prim_path,
        markers={
            name: _make_arrow_cfg(color, arrow_length)
            for name, color in AXIS_COLORS.items()
        },
    )
    return VisualizationMarkers(cfg=cfg)


def compute_axes_poses(
    position: torch.Tensor,
    orientation: torch.Tensor,
    arrow_length: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world-frame poses for XYZ axis arrows on an object.

    Each arrow is placed so its tail starts at the object origin, extending
    along the object's local +X, +Y, or +Z axis.

    Args:
        position: Object position, shape ``(3,)`` or ``(N, 3)``.
        orientation: Object orientation as (w,x,y,z) quaternion,
            shape ``(4,)`` or ``(N, 4)``.
        arrow_length: Arrow shaft length in meters.

    Returns:
        Tuple of (translations, quaternions, marker_indices):
            - translations: shape ``(N*3, 3)``
            - quaternions: shape ``(N*3, 4)``  (w,x,y,z)
            - marker_indices: shape ``(N*3,)``  int32 [0,1,2,...] for x,y,z
    """
    # Normalise to (N, D)
    if position.dim() == 1:
        position = position.unsqueeze(0)
    if orientation.dim() == 1:
        orientation = orientation.unsqueeze(0)

    n = position.shape[0]
    device = position.device
    half = arrow_length / 2.0

    # Local offsets: arrow midpoints along each axis (3, 3)
    local_offsets = torch.tensor([
        [half, 0.0, 0.0],
        [0.0, half, 0.0],
        [0.0, 0.0, half],
    ], device=device)

    # Expand for N objects: (N, 3, 3)
    offsets = local_offsets.unsqueeze(0).expand(n, -1, -1)
    # Rotate offsets by object orientation: (N, 3, 3)
    ori_expanded = orientation.unsqueeze(1).expand(-1, 3, -1)  # (N, 3, 4)
    world_offsets = math_utils.quat_apply(
        ori_expanded.reshape(-1, 4), offsets.reshape(-1, 3)
    ).reshape(n, 3, 3)

    # Translations: object pos + rotated offset → (N, 3, 3) → (N*3, 3)
    translations = (position.unsqueeze(1) + world_offsets).reshape(-1, 3)

    # Quaternions: compose object orientation with axis rotation → (N*3, 4)
    axis_quats = _AXIS_QUATS.to(device).unsqueeze(0).expand(n, -1, -1)  # (N, 3, 4)
    quats = math_utils.quat_mul(
        ori_expanded.reshape(-1, 4), axis_quats.reshape(-1, 4)
    ).reshape(-1, 4)

    # Marker indices: [0,1,2] repeated N times
    indices = _MARKER_INDICES.to(device).unsqueeze(0).expand(n, -1).reshape(-1)

    return translations, quats, indices
