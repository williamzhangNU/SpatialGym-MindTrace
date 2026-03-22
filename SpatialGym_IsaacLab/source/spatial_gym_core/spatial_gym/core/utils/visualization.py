"""Visualization utilities — axis bars for scene configs and debug markers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import MISSING

import torch
from pxr import Sdf, Usd

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

AXIS_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),  # red
    "y": (0.0, 1.0, 0.0),  # green
    "z": (0.0, 0.0, 1.0),  # blue
}

_AXIS_QUATS: dict[str, torch.Tensor] = {
    "x": quat_from_angle_axis(torch.tensor(math.pi / 2), torch.tensor([0.0, 1.0, 0.0])),
    "y": quat_from_angle_axis(torch.tensor(-math.pi / 2), torch.tensor([1.0, 0.0, 0.0])),
    "z": quat_from_angle_axis(torch.tensor(0.0), torch.tensor([0.0, 0.0, 1.0])),
}

_S2 = math.sqrt(2.0) / 2.0  # sin(π/4) = cos(π/4)


def _solid_mat(color: tuple[float, float, float]) -> sim_utils.PreviewSurfaceCfg:
    """Saturated diffuse material — no emissive light bleed."""
    return sim_utils.PreviewSurfaceCfg(
        diffuse_color=color, emissive_color=(0.0, 0.0, 0.0), metallic=0.0, roughness=0.4,
    )


def _xy_quat(angle: float) -> tuple[float, float, float, float]:
    """Quaternion rotating +Z to a direction at *angle* in the XY plane."""
    return (_S2, -math.sin(angle) * _S2, math.cos(angle) * _S2, 0.0)


def _apply_material(
    paths: list[str], mat_path: str, mat_cfg: sim_utils.PreviewSurfaceCfg, stage: Usd.Stage,
) -> None:
    """Bind a visual material and disable shadow casting on a list of prims."""
    mat_cfg.func(mat_path, mat_cfg)
    for p in paths:
        bind_visual_material(p, mat_path, stage=stage)
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool, True).Set(True)


@clone
def spawn_arrow(
    prim_path: str,
    cfg: ArrowCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a composite arrow (cylinder shaft + cone head) aligned along +Z.

    Creates an Xform with geometry children. No physics — visualization only.
    The arrow base sits at the origin of the Xform, pointing in +Z.
    Optionally adds a rotation arc near the tip (positive rotation = CW from base).
    """
    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    create_prim(prim_path, "Xform", translation=translation, orientation=orientation, stage=stage)

    shaft_len = cfg.length * (1.0 - cfg.head_frac)
    head_len = cfg.length * cfg.head_frac

    shaft_path = f"{prim_path}/shaft"
    create_prim(
        shaft_path, "Cylinder",
        translation=(0.0, 0.0, shaft_len / 2),
        attributes={"radius": cfg.shaft_radius, "height": shaft_len, "axis": "Z"},
        stage=stage,
    )

    head_path = f"{prim_path}/head"
    create_prim(
        head_path, "Cone",
        translation=(0.0, 0.0, shaft_len + head_len / 2),
        attributes={"radius": cfg.head_radius, "height": head_len, "axis": "Z"},
        stage=stage,
    )

    if cfg.visual_material is not None:
        _apply_material([shaft_path, head_path], f"{prim_path}/material", cfg.visual_material, stage)

    if cfg.show_rotation_arc:
        arc_paths = _spawn_rotation_arc(prim_path, cfg, shaft_len, stage)
        arc_mat = cfg.arc_visual_material or cfg.visual_material
        if arc_mat is not None:
            _apply_material(arc_paths, f"{prim_path}/arc_material", arc_mat, stage)

    return stage.GetPrimAtPath(prim_path)


def _spawn_rotation_arc(
    prim_path: str, cfg: ArrowCfg, shaft_len: float, stage: Usd.Stage,
) -> list[str]:
    """Spawn a 270-deg arc with arrowhead showing positive rotation direction.

    Returns:
        List of prim paths created (for material binding).
    """
    n_seg = 36
    sweep = math.radians(270.0)
    start = math.radians(75.0)

    arc_r = cfg.length * 0.22
    arc_z = shaft_len
    tube_r = cfg.shaft_radius * 0.55

    paths: list[str] = []

    for i in range(n_seg):
        t1 = start + sweep * (i / n_seg)
        t2 = start + sweep * ((i + 1) / n_seg)
        x1, y1 = arc_r * math.cos(t1), arc_r * math.sin(t1)
        x2, y2 = arc_r * math.cos(t2), arc_r * math.sin(t2)

        seg_path = f"{prim_path}/arc_{i}"
        create_prim(
            seg_path, "Cylinder",
            translation=((x1 + x2) / 2, (y1 + y2) / 2, arc_z),
            orientation=_xy_quat(math.atan2(y2 - y1, x2 - x1)),
            attributes={
                "radius": tube_r,
                "height": math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2),
                "axis": "Z",
            },
            stage=stage,
        )
        paths.append(seg_path)

    # Arrowhead cone at arc end, pointing along tangent
    end_t = start + sweep
    tan_angle = end_t + math.pi / 2
    cone_len = cfg.length * 0.06
    tip_x = arc_r * math.cos(end_t) + (cone_len / 2) * math.cos(tan_angle)
    tip_y = arc_r * math.sin(end_t) + (cone_len / 2) * math.sin(tan_angle)

    cone_path = f"{prim_path}/arc_tip"
    create_prim(
        cone_path, "Cone",
        translation=(tip_x, tip_y, arc_z),
        orientation=_xy_quat(tan_angle),
        attributes={"radius": tube_r * 2.5, "height": cone_len, "axis": "Z"},
        stage=stage,
    )
    paths.append(cone_path)
    return paths


@configclass
class ArrowCfg(SpawnerCfg):
    """Composite arrow (cylinder shaft + cone head) for axis visualization."""

    func: Callable = spawn_arrow

    length: float = MISSING
    """Total arrow length (shaft + head)."""

    shaft_radius: float = 0.008
    head_radius: float = 0.025
    head_frac: float = 0.25
    """Fraction of total length used for the cone head."""

    visual_material: sim_utils.PreviewSurfaceCfg | None = None
    show_rotation_arc: bool = False
    arc_visual_material: sim_utils.PreviewSurfaceCfg | None = None
    """Falls back to visual_material if None."""


def _make_axis_spawner(axis: str, length: float, *, show_rotation_arc: bool = False) -> ArrowCfg:
    """Create an ArrowCfg for one axis with appropriate color and proportions."""
    color = AXIS_COLORS[axis]
    arc_color = tuple(c + (1.0 - c) * 0.5 for c in color)
    return ArrowCfg(
        length=length,
        shaft_radius=length * 0.02,
        head_radius=length * 0.06,
        visual_material=_solid_mat(color),
        show_rotation_arc=show_rotation_arc,
        arc_visual_material=_solid_mat(arc_color) if show_rotation_arc else None,
    )


def make_axis_bar_cfg(
    axis: str,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bar_length: float = 1.5,
    *,
    show_rotation_arc: bool = False,
) -> AssetBaseCfg:
    """Static axis reference bar for scene configs."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/axis_" + axis,
        spawn=_make_axis_spawner(axis, bar_length, show_rotation_arc=show_rotation_arc),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=center, rot=tuple(_AXIS_QUATS[axis].tolist()),
        ),
    )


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

    axis_quats = torch.stack(list(_AXIS_QUATS.values())).to(device).unsqueeze(0).expand(n, -1, -1)
    ori_exp = orientation.unsqueeze(1).expand(-1, 3, -1)
    quats = quat_mul(ori_exp.reshape(-1, 4), axis_quats.reshape(-1, 4)).reshape(-1, 4)

    indices = torch.arange(3, device=device, dtype=torch.int32).repeat(n)
    return translations, quats, indices
