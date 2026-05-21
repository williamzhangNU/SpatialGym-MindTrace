"""Generate radius-1.25 m wrapper USDs for the 3 non-table0008 bases.

Mirrors export_bases.py's thin-wrapper approach but at TARGET_DIAMETER 2.5 m
(radius 1.25). Outputs into size_exp/ for the look experiments — the PR's own
table_bases/ keep the radius-1.0 wrappers untouched.

    /home/user/isaacsim/python.sh gen_r125_bases.py
"""

from __future__ import annotations

from pathlib import Path

from pxr import Gf, Usd, UsdGeom

SRC = Path("/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab"
           "/assets/scenes/mental_rotation_studio/table_bases/_src")
OUT = Path("/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab"
           "/tests_jingwen/attitude_matching/size_exp")
TARGET_DIAMETER = 2.5  # metres — radius 1.25

# (output stem, kujiale dir, mesh file)
TABLES = [
    ("table0007_r1.25", "kujiale_0003", "table_0007.usd"),
    ("table0009_r1.25", "kujiale_0003", "table_0009.usd"),
    ("table0035t0002_r1.25", "kujiale_0035", "table_0002.usd"),
]


def _aligned_size(stage: Usd.Stage, prim: Usd.Prim) -> Gf.Vec3d:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return rng.GetMax() - rng.GetMin()


def main() -> None:
    for stem, kd, mesh in TABLES:
        usd_path = OUT / f"{stem}.usd"
        if usd_path.exists():
            usd_path.unlink()
        stage = Usd.Stage.CreateNew(str(usd_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        base = UsdGeom.Xform.Define(stage, "/Root")
        stage.SetDefaultPrim(base.GetPrim())
        base.GetPrim().GetReferences().AddReference(str(SRC / kd / "Meshes" / mesh))

        size = _aligned_size(stage, base.GetPrim())
        horiz = max(size[0], size[1])
        scale = TARGET_DIAMETER / horiz if horiz > 1e-9 else 1.0
        base.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        stage.GetRootLayer().Save()

        scaled = _aligned_size(stage, base.GetPrim())
        print(f"[gen_r125] {stem}: source diam {horiz:.3f} m -> scale x{scale:.4f}  "
              f"-> bbox x={scaled[0]:.3f} y={scaled[1]:.3f} z={scaled[2]:.3f} m")


if __name__ == "__main__":
    main()
