"""Bake or unbake dataset-specific lighting in scene USD files.

Routed through the shared ``generate_asset.py`` CLI as the ``bake_scene_lighting``
type. Cross-task utility: any scene-level navigation task that consumes
3rd-party scene USDs (interioragent / internscenes-gen / scenesmith) can reuse it.

When baking, lighting values match the SceneCfg configuration exactly:

- **interioragent**: skip — scenes already have built-in lights.
- **internscenes-gen**:
    - DomeLight: intensity=2.0, exposure=10.0, white (1,1,1)
    - DistantLight: intensity=2.5, exposure=11.0, angle=0.53, rotateXYZ=(25,0,160)
- **scenesmith**:
    - DomeLight: intensity=1.3, exposure=9.5, peach (1,0.855,0.725)
    - SphereLight (point): intensity=100000, radius=0.02, white, at (4,1,6)

Lights are written **under the defaultPrim** of each USD so they are included
when IsaacSim loads the file via ``UsdFileCfg`` (which only loads defaultPrim).
Any stale ``/World/CameraRelocalization_*`` prims from previous runs are also removed.

The bake operation is **idempotent**: it checks whether each prim already exists
before adding it, so it is safe to run multiple times.

Unbaking removes all ``CameraRelocalization_*`` prims (both under defaultPrim and
``/World/``), restoring scenes to their original lighting state. After unbaking,
lighting is set dynamically via SceneCfg in the environment.

Dependencies: pxr (usd-core). Install in the asset-authoring env, not Isaac Sim
(usd-core conflicts with Omniverse's bundled pxr).
"""

from __future__ import annotations

import argparse
from pathlib import Path


# -- Dataset detection helpers (mirrors batch_precompute.py) --

def find_all_scenes(data_dir: Path) -> list[tuple[Path, str]]:
    """Find all scene directories and their dataset types under data_dir."""
    scenes: list[tuple[Path, str]] = []

    for p in sorted(data_dir.rglob("rooms.json")):
        scenes.append((p.parent, "interioragent"))

    for p in sorted(data_dir.rglob("StructureMesh/boundary_points.json")):
        scenes.append((p.parent.parent, "internscenes-gen"))

    for p in sorted(data_dir.rglob("room_geometry")):
        if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists():
            scenes.append((p.parent, "scenesmith"))

    seen: set[Path] = set()
    unique: list[tuple[Path, str]] = []
    for sd, dt in scenes:
        if sd not in seen:
            seen.add(sd)
            unique.append((sd, dt))
    return unique


def _find_usd(scene_dir: Path, dataset_type: str) -> Path | None:
    """Return the scene USD path, or None if not found."""
    if dataset_type == "interioragent":
        usds = [p for p in sorted(scene_dir.glob("*.usda")) if p.name != "background.usd"]
        return usds[0] if usds else None

    if dataset_type == "internscenes-gen":
        usd = scene_dir / "composed_scene.usd"
        return usd if usd.exists() else None

    if dataset_type == "scenesmith":
        usds = sorted((scene_dir / "mujoco" / "usd").glob("scene_*.usda"))
        return usds[0] if usds else None

    return None


# -- Stale prim cleanup --

_STALE_NAMES = ["CameraRelocalization_DomeLight", "CameraRelocalization_DistantLight", "CameraRelocalization_PointLight"]


def _remove_stale_world_prims(stage) -> None:
    """Remove any /World/CameraRelocalization_* prims left by previous (incorrect) runs."""
    from pxr import Sdf

    for name in _STALE_NAMES:
        path = Sdf.Path(f"/World/{name}")
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            stage.RemovePrim(path)
            print(f"  - Removed stale {path}")


# -- Unbake (remove all CameraRelocalization lights) --

def unbake_scene(usd_path: Path, dry_run: bool = False) -> None:
    """Remove all CameraRelocalization_* lighting prims from a scene USD.

    Strips prims both under the defaultPrim (correctly baked) and under
    ``/World/`` (stale from previous incorrect runs).

    Args:
        usd_path: Absolute path to the scene USD file.
        dry_run: If True, report what would be removed without writing.
    """
    print(f"  {'[DRY-RUN] ' if dry_run else ''}Unbaking: {usd_path}")

    try:
        from pxr import Usd, Sdf
    except ImportError:
        raise RuntimeError(
            "pxr (OpenUSD) is required. Run with IsaacSim python.sh or install usd-core."
        )

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        print(f"  ERROR: could not open {usd_path}")
        return

    dp = stage.GetDefaultPrim()
    base = dp.GetPath().pathString if dp.IsValid() else None

    removed = 0
    # Remove from defaultPrim
    if base:
        for name in _STALE_NAMES:
            path = Sdf.Path(f"{base}/{name}")
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                if not dry_run:
                    stage.RemovePrim(path)
                print(f"  - Removed {path}")
                removed += 1

    # Remove stale /World/ prims
    for name in _STALE_NAMES:
        path = Sdf.Path(f"/World/{name}")
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            if not dry_run:
                stage.RemovePrim(path)
            print(f"  - Removed {path}")
            removed += 1

    if removed == 0:
        print("  (no CameraRelocalization_* prims found)")
    elif not dry_run:
        stage.GetRootLayer().Save()
        print(f"  Saved: {usd_path}")


# -- Lighting bake functions --

def _bake_internscenes(stage, base: str) -> list[str]:
    """Add internscenes-gen lights under *base*. Returns status lines."""
    from pxr import UsdLux, UsdGeom, Sdf, Gf

    created: list[str] = []

    dome_path = Sdf.Path(f"{base}/CameraRelocalization_DomeLight")
    if not stage.GetPrimAtPath(dome_path).IsValid():
        dome = UsdLux.DomeLight.Define(stage, dome_path)
        dome.CreateIntensityAttr(2.0)
        dome.CreateExposureAttr(10.0)
        dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        dome.CreateDiffuseAttr(1.0)
        dome.CreateSpecularAttr(1.0)
        created.append(f"  + DomeLight {dome_path}")
    else:
        created.append(f"  ~ DomeLight {dome_path} (already exists)")

    dist_path = Sdf.Path(f"{base}/CameraRelocalization_DistantLight")
    if not stage.GetPrimAtPath(dist_path).IsValid():
        dist = UsdLux.DistantLight.Define(stage, dist_path)
        dist.CreateIntensityAttr(2.5)
        dist.CreateExposureAttr(11.0)
        dist.CreateAngleAttr(0.53)
        dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        dist_prim = stage.GetPrimAtPath(dist_path)
        xform = UsdGeom.Xformable(dist_prim)
        xform.AddRotateXYZOp()
        dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(25.0, 0.0, 160.0))
        created.append(f"  + DistantLight {dist_path}")
    else:
        created.append(f"  ~ DistantLight {dist_path} (already exists)")

    return created


def _bake_scenesmith(stage, base: str) -> list[str]:
    """Add scenesmith lights under *base*. Returns status lines."""
    from pxr import UsdLux, UsdGeom, Sdf, Gf

    created: list[str] = []

    dome_path = Sdf.Path(f"{base}/CameraRelocalization_DomeLight")
    if not stage.GetPrimAtPath(dome_path).IsValid():
        dome = UsdLux.DomeLight.Define(stage, dome_path)
        dome.CreateIntensityAttr(1.3)
        dome.CreateExposureAttr(9.5)
        dome.CreateColorAttr(Gf.Vec3f(1.0, 0.855, 0.725))
        dome.CreateDiffuseAttr(1.0)
        dome.CreateSpecularAttr(1.0)
        created.append(f"  + DomeLight {dome_path}")
    else:
        created.append(f"  ~ DomeLight {dome_path} (already exists)")

    point_path = Sdf.Path(f"{base}/CameraRelocalization_PointLight")
    if not stage.GetPrimAtPath(point_path).IsValid():
        light = UsdLux.SphereLight.Define(stage, point_path)
        light.CreateIntensityAttr(100000.0)
        light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        light.CreateTreatAsPointAttr(True)
        light.CreateRadiusAttr(0.02)
        light_prim = stage.GetPrimAtPath(point_path)
        xform = UsdGeom.Xformable(light_prim)
        xform.AddTranslateOp()
        light_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(4.0, 1.0, 6.0))
        created.append(f"  + SphereLight (point) {point_path}")
    else:
        created.append(f"  ~ SphereLight {point_path} (already exists)")

    return created


def bake_scene(usd_path: Path, dataset_type: str, dry_run: bool = False) -> None:
    """Open a scene USD and bake lighting prims in-place.

    Lights are written under the USD's defaultPrim so they are included when
    IsaacSim loads the file via UsdFileCfg (which only imports defaultPrim).

    Args:
        usd_path: Absolute path to the scene USD file.
        dataset_type: One of ``"internscenes-gen"`` or ``"scenesmith"``.
            InteriorAgent scenes are skipped (they have built-in lights).
        dry_run: If True, report what would be done without writing.
    """
    if dataset_type == "interioragent":
        print(f"  SKIP (interioragent — has built-in lights): {usd_path.name}")
        return

    print(f"  {'[DRY-RUN] ' if dry_run else ''}Baking {dataset_type}: {usd_path}")

    try:
        from pxr import Usd
    except ImportError:
        raise RuntimeError(
            "pxr (OpenUSD) is required. Run with IsaacSim python.sh or install usd-core."
        )

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        print(f"  ERROR: could not open {usd_path}")
        return

    # Resolve defaultPrim — lights must live inside it so UsdFileCfg picks them up
    dp = stage.GetDefaultPrim()
    if not dp.IsValid():
        print(f"  ERROR: no defaultPrim set in {usd_path.name} — cannot bake lights")
        return
    base = dp.GetPath().pathString
    print(f"  defaultPrim: {base}")

    # Remove stale /World/CameraRelocalization_* prims from previous (incorrect) runs
    if not dry_run:
        _remove_stale_world_prims(stage)

    if dataset_type == "internscenes-gen":
        actions = _bake_internscenes(stage, base)
    elif dataset_type == "scenesmith":
        actions = _bake_scenesmith(stage, base)
    else:
        print(f"  SKIP (unknown dataset type: {dataset_type})")
        return

    for line in actions:
        print(line)

    if not dry_run:
        stage.GetRootLayer().Save()
        print(f"  Saved: {usd_path}")


def add_args(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags on the subparser for ``bake_scene_lighting``."""
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="Root directory containing scene data.",
    )
    parser.add_argument(
        "--dataset-type", type=str, default=None,
        choices=["interioragent", "internscenes-gen", "scenesmith"],
        help="Process only scenes of this type (default: all non-interioragent).",
    )
    parser.add_argument(
        "--unbake", action="store_true",
        help="Remove all CameraRelocalization_* lighting prims instead of adding them.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be done without writing any files.",
    )


def run(args: argparse.Namespace) -> None:
    """Bake (or unbake) lighting for every discovered scene under ``--data-dir``."""
    data_dir = args.data_dir.resolve()
    all_scenes = find_all_scenes(data_dir)

    if args.dataset_type:
        all_scenes = [(sd, dt) for sd, dt in all_scenes if dt == args.dataset_type]

    mode = "unbake" if args.unbake else "bake"
    print(f"Found {len(all_scenes)} scenes under {data_dir}  [mode: {mode}]")
    if args.dry_run:
        print("DRY-RUN mode: no files will be written.\n")

    skipped = 0
    processed = 0
    for scene_dir, dataset_type in all_scenes:
        usd = _find_usd(scene_dir, dataset_type)
        if usd is None:
            print(f"\n[{scene_dir.name}] SKIP — no USD found for {dataset_type}")
            skipped += 1
            continue

        print(f"\n[{scene_dir.name}]")
        if args.unbake:
            unbake_scene(usd, dry_run=args.dry_run)
            processed += 1
        else:
            bake_scene(usd, dataset_type, dry_run=args.dry_run)
            if dataset_type != "interioragent":
                processed += 1

    verb = "unbaked" if args.unbake else "baked"
    print(f"\nDone: {processed} scene(s) {verb}, {skipped} skipped (no USD).")
    if args.dry_run:
        print("Re-run without --dry-run to write changes.")
