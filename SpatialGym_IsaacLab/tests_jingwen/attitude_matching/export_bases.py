"""Export 4 round Kujiale tables as mental-rotation base assets.

Approach — keep the *original* materials. The Kujiale meshes reference their
materials by relative path (``../Materials/*.mdl``), and the Unreal-exported MDL
uses ``using .::OmniUe4Function`` style imports, so the materials only resolve
while the ``Meshes/`` <-> ``Materials/`` directory layout is intact. Therefore
we do NOT flatten: instead we copy each source mesh plus the material files it
needs into a self-contained ``_src/`` tree, and emit a thin per-table wrapper
USD that references the copied mesh (relative path) and applies the uniform
scale (horizontal diameter 2.5 m, i.e. radius 1.25 m).

The whole output folder is self-contained — tar it and it works on any machine
(only the stock Omniverse core MDL is assumed, which ships with Isaac Sim).

Run with Isaac Sim's python (pure ``pxr``)::

    /home/user/isaacsim/python.sh export_bases.py
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils

# Output into the repo's scene-assets folder (mr-table-base PR).
OUT_DIR = Path(
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab"
    "/assets/scenes/mental_rotation_studio/table_bases"
)
SRC_SUBDIR = "_src"  # copied source meshes + materials live here
SRC_ROOT = Path("/home/user/jingwen/Data/test_subset/interioragent")
TARGET_DIAMETER = 2.5  # meters — horizontal extent, i.e. radius 1.25 m
_TEX_EXT = (".png", ".jpg", ".jpeg", ".exr", ".hdr")
# Unreal-exported MDL sibling import, e.g. ``using .::OmniUe4Function``.
_MDL_IMPORT = re.compile(r"(?:using|import)\s+\.::([A-Za-z0-9_]+)")

# (output base name, kujiale dir, mesh file) — the 4 round tables picked from
# the attitude_matching montage (kujiale_0003 last three + kujiale_0035 last).
TABLES = [
    ("base_kujiale0003_table0007", "kujiale_0003", "table_0007.usd"),
    ("base_kujiale0003_table0008", "kujiale_0003", "table_0008.usd"),
    ("base_kujiale0003_table0009", "kujiale_0003", "table_0009.usd"),
    ("base_kujiale0035_table0002", "kujiale_0035", "table_0002.usd"),
]


def _aligned_size(stage: Usd.Stage, prim: Usd.Prim) -> Gf.Vec3d:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return rng.GetMax() - rng.GetMin()


def _needed_mdl(mat_dir: Path, meshes: list[Path]) -> set[str]:
    """MDL module names a set of meshes actually need.

    Every ``.mdl`` referenced by a mesh shader, plus the transitive
    ``using .::X`` sibling-import closure — so the import chain stays complete
    without copying the whole Materials folder.
    """
    seed: set[str] = set()
    for mesh in meshes:
        stage = Usd.Stage.Open(str(mesh))
        for prim in stage.Traverse():
            shader = UsdShade.Shader(prim)
            if shader:
                src = shader.GetSourceAsset("mdl")
                if src:
                    seed.add(Path(src.path).stem)

    closure: set[str] = set()
    stack = list(seed)
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        closure.add(name)
        mdl = mat_dir / f"{name}.mdl"
        if mdl.is_file():
            stack += _MDL_IMPORT.findall(mdl.read_text(errors="ignore"))
    return closure


def copy_sources() -> None:
    """Copy each needed mesh + the material files it actually uses into ``_src/``.

    Only the ``.mdl`` files reachable from a mesh's shaders (plus their
    ``using .::`` sibling-import closure) are copied — not the whole Materials
    folder; textures are copied only if a mesh references them.
    """
    src_root_out = OUT_DIR / SRC_SUBDIR

    n_mdl = 0
    for kd in sorted({kd for _, kd, _ in TABLES}):
        src_mat = SRC_ROOT / kd / "Materials"
        dst_mat = src_root_out / kd / "Materials"
        dst_mat.mkdir(parents=True, exist_ok=True)
        meshes = [SRC_ROOT / k / "Meshes" / m for _, k, m in TABLES if k == kd]
        for name in sorted(_needed_mdl(src_mat, meshes)):
            mdl = src_mat / f"{name}.mdl"
            if mdl.is_file():
                shutil.copy2(mdl, dst_mat / mdl.name)
                n_mdl += 1
        print(f"[export_bases] copied {len(list(dst_mat.glob('*.mdl')))} .mdl for {kd}")
    print(f"[export_bases] {n_mdl} .mdl total (closure of mesh-referenced materials)")

    n_tex = 0
    for _, kd, mesh in TABLES:
        src_mesh = SRC_ROOT / kd / "Meshes" / mesh
        dst_mesh = src_root_out / kd / "Meshes" / mesh
        dst_mesh.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_mesh, dst_mesh)

        # textures the mesh references (preserve path relative to Materials/)
        _, assets, _ = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(src_mesh)))
        mat_root = SRC_ROOT / kd / "Materials"
        for asset in assets:
            ap = Path(str(asset))
            if ap.suffix.lower() not in _TEX_EXT or not ap.is_file():
                continue
            try:
                rel = ap.relative_to(mat_root)
            except ValueError:
                rel = Path("Textures") / ap.name
            dst_tex = src_root_out / kd / "Materials" / rel
            dst_tex.parent.mkdir(parents=True, exist_ok=True)
            if not dst_tex.exists():
                shutil.copy2(ap, dst_tex)
                n_tex += 1
    print(f"[export_bases] copied {n_tex} referenced textures")


def export_one(name: str, kd: str, mesh: str) -> None:
    """Write a thin wrapper USD: references the copied mesh + applies scale."""
    usd_path = OUT_DIR / f"{name}.usd"
    rel_ref = f"./{SRC_SUBDIR}/{kd}/Meshes/{mesh}"  # relative -> folder is portable

    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    base = UsdGeom.Xform.Define(stage, "/Root")  # /Root default prim — assets convention
    stage.SetDefaultPrim(base.GetPrim())
    base.GetPrim().GetReferences().AddReference(rel_ref)

    size = _aligned_size(stage, base.GetPrim())
    horiz = max(size[0], size[1])
    scale = TARGET_DIAMETER / horiz if horiz > 1e-9 else 1.0
    base.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    stage.GetRootLayer().Save()

    scaled = _aligned_size(stage, base.GetPrim())
    print(f"[export_bases] {name}")
    print(f"    source diameter {horiz:.3f} m  ->  scale x{scale:.4f}")
    print(f"    scaled bbox  x={scaled[0]:.3f}  y={scaled[1]:.3f}  z={scaled[2]:.3f} m  "
          f"-> {usd_path.name}")


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    copy_sources()
    for name, kd, mesh in TABLES:
        export_one(name, kd, mesh)
    print(f"\n[export_bases] done -> {OUT_DIR} (tar this whole folder to share)")


if __name__ == "__main__":
    main()
