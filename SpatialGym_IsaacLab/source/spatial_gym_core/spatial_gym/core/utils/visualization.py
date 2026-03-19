"""Visualization utilities — axis bars for scene configs and debug markers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import MISSING

import torch
from pxr import Usd

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

AXIS_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),       # red
    "y": (0.0, 0.35, 1.0),      # blue
    "z": (1.0, 0.95, 0.0),      # yellow
}

# Quats that rotate a +Z-aligned arrow to each world axis.
_AXIS_QUATS = torch.stack([
    quat_from_angle_axis(torch.tensor(math.pi / 2), torch.tensor([0.0, 1.0, 0.0])),     # +Z → +X
    quat_from_angle_axis(torch.tensor(-math.pi / 2), torch.tensor([1.0, 0.0, 0.0])),    # +Z → +Y
    quat_from_angle_axis(torch.tensor(0.0), torch.tensor([0.0, 0.0, 1.0])),              # +Z (identity)
])


# ---------------------------------------------------------------------------
# Composite arrow spawner (cylinder shaft + cone head, no physics)
# ---------------------------------------------------------------------------

@clone
def spawn_arrow(
    prim_path: str,
    cfg: ArrowCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a composite arrow (cylinder shaft + cone head) aligned along +Z.

    Creates an Xform with two geometry children. No physics — visualization only.
    The arrow base sits at the origin of the Xform, pointing in +Z.
    """
    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    create_prim(prim_path, "Xform", translation=translation, orientation=orientation, stage=stage)

    shaft_len = cfg.length * (1.0 - cfg.head_frac)
    head_len = cfg.length * cfg.head_frac

    # Shaft: cylinder centered at z = shaft_len/2 (base at origin)
    shaft_path = f"{prim_path}/shaft"
    create_prim(
        shaft_path, "Cylinder",
        translation=(0.0, 0.0, shaft_len / 2),
        attributes={"radius": cfg.shaft_radius, "height": shaft_len, "axis": "Z"},
        stage=stage,
    )

    # Head: cone sitting on top of shaft
    head_path = f"{prim_path}/head"
    create_prim(
        head_path, "Cone",
        translation=(0.0, 0.0, shaft_len + head_len / 2),
        attributes={"radius": cfg.head_radius, "height": head_len, "axis": "Z"},
        stage=stage,
    )

    # Shared material for both parts
    if cfg.visual_material is not None:
        mat_path = f"{prim_path}/material"
        cfg.visual_material.func(mat_path, cfg.visual_material)
        bind_visual_material(shaft_path, mat_path, stage=stage)
        bind_visual_material(head_path, mat_path, stage=stage)

    return stage.GetPrimAtPath(prim_path)


@configclass
class ArrowCfg(SpawnerCfg):
    """Composite arrow (cylinder shaft + cone head) for axis visualization."""

    func: Callable = spawn_arrow

    length: float = MISSING
    """Total arrow length (shaft + head)."""

    shaft_radius: float = 0.008
    """Radius of the cylinder shaft."""

    head_radius: float = 0.025
    """Radius of the cone head."""

    head_frac: float = 0.25
    """Fraction of total length used for the cone head."""

    visual_material: sim_utils.PreviewSurfaceCfg | None = None
    """Visual material applied to both shaft and head."""


def _make_axis_spawner(axis: str, length: float) -> ArrowCfg:
    """Create an ArrowCfg for one axis with appropriate color and proportions."""
    color = AXIS_COLORS[axis]
    return ArrowCfg(
        length=length,
        shaft_radius=length * 0.02,
        head_radius=length * 0.06,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            emissive_color=tuple(min(1.0, c * 0.35 + 0.2) for c in color),
            metallic=0.0,
            roughness=0.15,
        ),
    )


# ---------------------------------------------------------------------------
# Scene-cfg helper (one AssetBaseCfg per axis)
# ---------------------------------------------------------------------------

def make_axis_bar_cfg(
    axis: str,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bar_length: float = 1.5,
) -> AssetBaseCfg:
    """Static axis reference bar for scene configs."""
    spawner = _make_axis_spawner(axis, bar_length)
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/axis_" + axis,
        spawn=spawner,
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=center,
            rot=tuple(_AXIS_QUATS[idx].tolist()),
        ),
    )


# ---------------------------------------------------------------------------
# Debug markers (used by scripts/debug/visualize_axes.py)
# ---------------------------------------------------------------------------

def create_axes_markers(
    prim_path: str = "/Visuals/AxisMarkers",
    arrow_length: float = 0.4,
) -> VisualizationMarkers:
    """Create XYZ axis markers."""
    spawners = {axis: _make_axis_spawner(axis, arrow_length) for axis in AXIS_COLORS}
    return VisualizationMarkers(cfg=VisualizationMarkersCfg(prim_path=prim_path, markers=spawners))


def compute_axes_poses(
    position: torch.Tensor,
    orientation: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world-frame poses for XYZ axis arrows (origin at base).

    Args:
        position: Positions, shape ``(3,)`` or ``(N, 3)``.
        orientation: Optional (w,x,y,z) quaternion, shape ``(4,)`` or ``(N, 4)``.

    Returns:
        ``(translations, quaternions, marker_indices)`` for ``VisualizationMarkers.visualize()``.
    """
    if position.dim() == 1:
        position = position.unsqueeze(0)
    n = position.shape[0]
    device = position.device

    if orientation is None:
        orientation = torch.zeros(n, 4, device=device)
        orientation[:, 0] = 1.0
    if orientation.dim() == 1:
        orientation = orientation.unsqueeze(0)

    translations = position.unsqueeze(1).expand(-1, 3, -1).contiguous().reshape(-1, 3)

    axis_quats = _AXIS_QUATS.to(device).unsqueeze(0).expand(n, -1, -1)
    ori_exp = orientation.unsqueeze(1).expand(-1, 3, -1)
    quats = quat_mul(ori_exp.reshape(-1, 4), axis_quats.reshape(-1, 4)).reshape(-1, 4)

    indices = torch.arange(3, device=device, dtype=torch.int32).repeat(n)
    return translations, quats, indices
