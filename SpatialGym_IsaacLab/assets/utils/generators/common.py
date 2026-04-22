"""Shared USD authoring and manifest helpers for SpatialGym asset generators.

All functions operate on an open ``Usd.Stage``.
No Isaac Lab or Omniverse runtime dependencies — only ``pxr`` and ``trimesh``.
"""

from __future__ import annotations

import json
from pathlib import Path

import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def create_stage(output_path: str | Path) -> tuple[Usd.Stage, UsdGeom.Xform]:
    """Create a Z-up, SI-unit USD stage with /Root Xform.  Caller must call stage.Save()."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    return stage, root


def create_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    roughness: float = 0.65,
    metallic: float = 0.0,
) -> UsdShade.Material:
    """Define a UsdPreviewSurface material at ``path``."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness",    Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic",     Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def write_mesh(
    stage: Usd.Stage,
    prim_path: str,
    mesh: trimesh.Trimesh,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_z: float = 0.0,
) -> UsdGeom.Mesh:
    """Write a trimesh as a flat-shaded UsdGeom.Mesh prim.

    Composes as ``T * R`` — rotate around the mesh origin, then translate. USD
    applies the LAST op in xformOpOrder first, so rotate must be appended AFTER
    translate; swapping the order rotates the world-space position (bug).
    """
    usd_mesh = UsdGeom.Mesh.Define(stage, prim_path)
    usd_mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v) for v in mesh.vertices.tolist()]))
    usd_mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(mesh.faces.flatten().tolist()))
    usd_mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(mesh.faces)))
    usd_mesh.GetSubdivisionSchemeAttr().Set("bilinear")
    usd_mesh.AddTranslateOp().Set(Gf.Vec3d(*position))
    if rot_z != 0.0:
        usd_mesh.AddRotateZOp().Set(float(rot_z))
    return usd_mesh


def bind_material(prim: Usd.Prim, material: UsdShade.Material) -> None:
    """Apply MaterialBindingAPI and bind ``material`` to ``prim``."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def write_manifest(
    output_dir: Path,
    entries: list[dict],
    root_key: str = "objects",
) -> Path:
    """Write *entries* to ``manifest.json`` in *output_dir*.  Returns the manifest path."""
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({root_key: entries}, f, indent=2)
    return manifest_path
