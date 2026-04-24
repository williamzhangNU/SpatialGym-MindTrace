"""Physically remove ceiling-mounted objects from SceneSmith scene USDs.

SceneSmith USDs include ceiling-mounted lights / fans / grilles that obstruct
camera views from below and clutter renders used by SpatialGym navigation
tasks. This script walks ``mujoco/usd/Payload/Geometry.usda`` in each scene
directory and deletes (via ``stage.RemovePrim``) every top-level object whose
name matches one of the ceiling-mounted categories we surveyed from the
``combined_house/house.dmd.yaml`` metadata. The prim's spec is stripped from
the layer — the file no longer contains it after save.

This mirrors the approach used for internscenes-gen, where ceiling lights are
excluded at the GLB → USD conversion stage (see
``data_converter/datasets/internscenes/compose_genscene.py``). SceneSmith USDs
are already built, so we post-process them instead.

Categories removed (from the scenesmith asset catalogue):
    ceiling_fan, cylinder_downlight, exhaust_fan_grille, flush_mount,
    linear_ceiling_light, pendant_light, recessed_downlight, recessed_light,
    semi_flush_light, track_light, track_lighting, smoke_detector,
    smoke_co_detector, wifi_access_point.

The last three (smoke/CO detectors, Wi-Fi access point) are mounted flat to
the ceiling at z ≈ 2.6–3.0 m in the source USDs and otherwise show up as
small dots on the ceiling in renders. They were confirmed ceiling-mounted
by inspecting per-prim ``xformOp:translate`` z-values across the test_subset
scenes (all instances at z ≥ 2.5 m, well above wall-mounted items).

Usage:
    # Single scene
    python strip_ceiling.py \\
        --scene-dir /home/user/jingwen/Data/test_subset/scenesmith/house/scene_047

    # All scenesmith scenes under a dataset root
    python strip_ceiling.py \\
        --dataset-dir /home/user/jingwen/Data/test_subset/scenesmith

    # Dry run — print matches without modifying
    python strip_ceiling.py --dataset-dir ... --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pxr import Usd


# Full names observed in scenesmith's ``house.dmd.yaml`` for ceiling-mounted
# items. Each prim is named ``{room}_{category}_{index}`` (e.g.
# ``bedroom_recessed_downlight_3``), so the regex anchors the category at the
# end of the string with an optional ``_<digits>`` tail. ``track_light`` and
# ``track_lighting`` are listed separately because the regex requires an exact
# category match (the ``ing`` suffix would otherwise fall outside the allowed
# trailing pattern).
CEILING_CATEGORIES: tuple[str, ...] = (
    # Lights / fans / grilles mounted in or below the ceiling plane.
    "ceiling_fan",
    "cylinder_downlight",
    "exhaust_fan_grille",
    "flush_mount",
    "linear_ceiling_light",
    "pendant_light",
    "recessed_downlight",
    "recessed_light",
    "semi_flush_light",
    "track_light",
    "track_lighting",
    # Flat ceiling fixtures: detectors / access points at z ≈ 2.6–3.0 m.
    "smoke_co_detector",   # must precede smoke_detector (longer match first)
    "smoke_detector",
    "wifi_access_point",
)

CEILING_RE: re.Pattern = re.compile(
    rf"(?:^|_)({'|'.join(CEILING_CATEGORIES)})(?:_\d+)?$",
    re.IGNORECASE,
)


def find_geometry_usd(scene_dir: Path) -> Path | None:
    """Return the path to ``mujoco/usd/Payload/Geometry.usda`` for a scene, or None."""
    candidate = scene_dir / "mujoco" / "usd" / "Payload" / "Geometry.usda"
    return candidate if candidate.exists() else None


def iter_top_level_geometry_xforms(stage: Usd.Stage) -> list[Usd.Prim]:
    """Return the per-object Xform prims at ``/<root>/Geometry/<object>``.

    Uses ``GetAllChildren`` so inactive children (e.g. from a prior
    deactivation pass) are still included and can be removed.
    """
    targets: list[Usd.Prim] = []
    for root in stage.GetPseudoRoot().GetAllChildren():
        geometry_scope = root.GetChild("Geometry")
        if not geometry_scope or not geometry_scope.IsValid():
            continue
        targets.extend(geometry_scope.GetAllChildren())
    return targets


def process_scene(scene_dir: Path, *, dry_run: bool) -> dict:
    """Remove ceiling-mounted prims from one scene's ``Geometry.usda``.

    Uses ``stage.RemovePrim`` to strip each matching prim's spec from the
    layer — the file no longer contains it after save. Prims already
    deactivated by an earlier run of this script are still removed here.

    Args:
        scene_dir: Scene root directory (e.g. ``.../scenesmith/house/scene_047``).
        dry_run: If True, only print matches without modifying the file.

    Returns:
        Dict with ``scene``, ``matched`` (list of prim names), ``written`` (bool).
    """
    result: dict = {"scene": scene_dir.name, "matched": [], "written": False}

    geom_path = find_geometry_usd(scene_dir)
    if geom_path is None:
        print(f"  [SKIP] {scene_dir.name}: no Geometry.usda")
        return result

    stage = Usd.Stage.Open(str(geom_path))
    to_remove: list[Usd.Prim] = []
    for prim in iter_top_level_geometry_xforms(stage):
        if CEILING_RE.search(prim.GetName()):
            result["matched"].append(prim.GetName())
            to_remove.append(prim)

    if dry_run:
        print(f"  [DRY] {scene_dir.name}: would remove "
              f"{len(to_remove)} ceiling prims")
        return result

    if not to_remove:
        print(f"  {scene_dir.name}: no ceiling prims found — no change")
        return result

    for prim in to_remove:
        stage.RemovePrim(prim.GetPath())
    stage.GetRootLayer().Save()
    result["written"] = True
    print(f"  {scene_dir.name}: removed {len(to_remove)} ceiling prims → saved")
    return result


def find_scene_dirs(root: Path) -> list[Path]:
    """Find scenesmith scene directories under ``root`` (matches SpatialGym convention)."""
    return sorted({
        p.parent for p in root.rglob("room_geometry")
        if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists()
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Physically remove ceiling-mounted objects from scenesmith USDs.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene-dir", type=Path,
                     help="Process a single scene directory.")
    src.add_argument("--dataset-dir", type=Path,
                     help="Process all scenes under this dataset root.")
    parser.add_argument("--dry-run", action="store_true",
                        help="List matches without modifying the USDs.")
    args = parser.parse_args()

    if args.scene_dir:
        scenes = [args.scene_dir.resolve()]
    else:
        scenes = find_scene_dirs(args.dataset_dir.resolve())
        if not scenes:
            print(f"No scenesmith scenes found under {args.dataset_dir}")
            sys.exit(1)

    print(f"Processing {len(scenes)} scene(s)...")
    total_matched = 0
    for scene in scenes:
        r = process_scene(scene, dry_run=args.dry_run)
        total_matched += len(r["matched"])

    mode = "would be removed" if args.dry_run else "removed"
    print(f"\nDone. {total_matched} ceiling prim(s) {mode} across "
          f"{len(scenes)} scene(s).")


if __name__ == "__main__":
    main()
