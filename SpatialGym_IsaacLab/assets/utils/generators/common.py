"""Shared helpers for SpatialGym asset generators.

USD authoring + manifest writing operate on an open ``Usd.Stage``;
``even_difficulties`` is a pure-Python scheduling utility used by every
generator that supports a multi-valued ``-d / --difficulty`` flag.

No Isaac Lab or Omniverse runtime dependencies — only ``pxr`` and ``trimesh``.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Callable
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def even_difficulties(difficulties: list[int], count: int) -> list[int]:
    """Spread ``count`` samples evenly across ``difficulties``.

    The remainder ``count % len(difficulties)`` is assigned to the difficulties
    listed first, so the order of ``-d 1 2 3`` is preserved deterministically::

        even_difficulties([1, 2, 3], 10) == [1,1,1,1, 2,2,2, 3,3,3]
        even_difficulties([1, 2, 3], 9)  == [1,1,1,    2,2,2, 3,3,3]

    Args:
        difficulties: Difficulty levels in user-supplied order. Must be non-empty.
        count: Total number of samples to produce.

    Returns:
        A flat list of length ``count``; difficulty ``d`` appears
        ``floor(count / k) + (1 if d is among the first count % k else 0)`` times.
    """
    base, rem = divmod(count, len(difficulties))
    return [d for i, d in enumerate(difficulties) for _ in range(base + (1 if i < rem else 0))]


def with_retries(max_retries: int = 100) -> Callable[[Callable], Callable]:
    """Decorator: re-call the wrapped fn while it returns ``None``.

    Wrapped fn must mutate external state (e.g. an outer RNG) so retries differ;
    raises ``RuntimeError`` after ``max_retries`` failures. The single-attempt
    fn remains accessible via ``__wrapped__``.
    """
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for _ in range(max_retries):
                result = fn(*args, **kwargs)
                if result is not None:
                    return result
            raise RuntimeError(
                f"{fn.__name__} returned None for {max_retries} consecutive attempts"
            )
        return wrapper
    return decorator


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
