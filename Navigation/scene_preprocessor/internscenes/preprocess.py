"""InternScenes-Gen scene preprocessor.

Each scene is a single composed_scene.usd with all objects embedded and shared
materials under /root/_materials/. We:
  1. Sample sampleable objects with category-priority round-robin.
  2. Write background.usd  — scene with sampled prims deactivated.
  3. Write objects/{idx}_{cat}.usd  — per-target "inverse background" wrapper:
       sublayers composed_scene.usd (preserving material bindings), deactivates
       all world siblings, and resets the target's xformOpOrder to identity so
       Isaac Lab can place it via the transform stored in sampled_targets.json.
  4. Write sampled_targets.json  — selected objects with world-space transforms.
  5. Write scene_manifest.json  — compatible with assets.load_manifest().

Usage:
    python preprocess.py \\
        --dataset-dir /home/user/jingwen/Data/test_subset/internscenes-gen \\
        --sampleable-json .../object_sampler/internscenes/outputs/sampleable_per_scene.json \\
        [--max-targets 10] [--seed 42] [--scene-id livingroom/7209]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
import random

_PREPROCESSOR_DIR = Path(__file__).parent.parent
if str(_PREPROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(_PREPROCESSOR_DIR))

from common.sampling import sample_targets  # noqa: E402

from pxr import Usd, UsdGeom  # noqa: E402

# Regex matching internscenes prim names: _{index}_{category}_{rest}
_OBJ_PRIM_RE = re.compile(r"^_(\d+)_([A-Za-z0-9]+)_")


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class PrimInfo:
    """All data needed to place a target object in Isaac Lab."""

    id: str                   # short id, e.g. "11_book"
    category: str             # e.g. "book"
    prim_path: str            # USD path in composed_scene.usd, e.g. "/root/world/_11_book_..."
    source_usd: str           # loadable wrapper USD relative to scene dir, e.g. "objects/11_book.usd"
    translate: list[float]    # [x, y, z] in scene units (metres) — world position in original scene
    orient_wxyz: list[float]  # [w, x, y, z]
    scale: list[float]        # [sx, sy, sz]


# ──────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ──────────────────────────────────────────────────────────────────────────────


def _parse_prim_name(prim_name: str, sampleable_cats: set[str]) -> tuple[str, str] | None:
    """Return (short_id, category) if prim_name is a sampleable object, else None.

    Prim names follow the pattern _{index}_{category}_{source_info}.
    """
    m = _OBJ_PRIM_RE.match(prim_name)
    if not m:
        return None
    idx, cat = m.group(1), m.group(2).lower()
    if cat not in sampleable_cats:
        return None
    return f"{idx}_{cat}", cat


def parse_sampleable_prims(usd_path: Path, sampleable_cats: set[str]) -> list[PrimInfo]:
    """Traverse composed_scene.usd and collect all sampleable prims with transforms.

    Only considers direct children of /root/world (depth=3), matching the flat
    internscenes prim structure.

    Args:
        usd_path: Absolute path to composed_scene.usd.
        sampleable_cats: Sampleable category names for this scene.

    Returns:
        List of PrimInfo for every sampleable instance found.
    """
    stage = Usd.Stage.Open(str(usd_path))
    results: list[PrimInfo] = []

    for prim in stage.Traverse():
        path_parts = prim.GetPath().pathString.split("/")
        # Only /root/world/{name} — depth=3 (["", "root", "world", name])
        if len(path_parts) != 4 or path_parts[1] != "root" or path_parts[2] != "world":
            continue

        parsed = _parse_prim_name(prim.GetName(), sampleable_cats)
        if parsed is None:
            continue
        short_id, category = parsed

        xformable = UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}

        translate = [0.0, 0.0, 0.0]
        orient_wxyz = [1.0, 0.0, 0.0, 0.0]
        scale = [1.0, 1.0, 1.0]

        if "xformOp:translate" in ops:
            t = ops["xformOp:translate"].Get()
            translate = [t[0], t[1], t[2]]
        if "xformOp:orient" in ops:
            q = ops["xformOp:orient"].Get()
            imag = q.GetImaginary()
            orient_wxyz = [q.GetReal(), imag[0], imag[1], imag[2]]
        if "xformOp:scale" in ops:
            s = ops["xformOp:scale"].Get()
            scale = [s[0], s[1], s[2]]

        results.append(PrimInfo(
            id=short_id,
            category=category,
            prim_path=prim.GetPath().pathString,
            source_usd=f"objects/{short_id}.usd",
            translate=translate,
            orient_wxyz=orient_wxyz,
            scale=scale,
        ))

    return results


def _get_all_world_child_paths(usd_path: Path) -> list[str]:
    """Return prim paths of all direct children under /root/world."""
    stage = Usd.Stage.Open(str(usd_path))
    world_prim = stage.GetPrimAtPath("/root/world")
    if not world_prim or not world_prim.IsValid():
        raise RuntimeError(f"Could not find /root/world in {usd_path}")
    return [child.GetPath().pathString for child in world_prim.GetChildren()]


# ──────────────────────────────────────────────────────────────────────────────
# Output writers
# ──────────────────────────────────────────────────────────────────────────────


def write_background_usd(
    out_path: Path,
    composed_scene_name: str,
    target_prim_paths: list[str],
) -> None:
    """Write a USD that sublayers composed_scene.usd with target prims deactivated.

    Args:
        out_path: Destination path for background.usd (same dir as composed_scene.usd).
        composed_scene_name: Filename of the source USD (e.g. "composed_scene.usd").
        target_prim_paths: Full prim paths of targets to deactivate.
    """
    src_stage = Usd.Stage.Open(str(out_path.parent / composed_scene_name))
    up_axis = UsdGeom.GetStageUpAxis(src_stage)
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(src_stage)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    stage.GetRootLayer().subLayerPaths.append(f"./{composed_scene_name}")

    for prim_path in target_prim_paths:
        stage.OverridePrim(prim_path).SetActive(False)

    stage.Save()


def write_object_wrapper_usd(
    out_path: Path,
    composed_scene_rel: str,
    all_world_child_paths: list[str],
    target: PrimInfo,
    up_axis: str,
    meters_per_unit: float,
) -> None:
    """Write a per-target wrapper USD that isolates one object with its materials.

    Strategy: sublayer the full composed_scene.usd (so /root/_materials/ resolves),
    deactivate all world siblings, and reset the target's xformOpOrder to identity
    (empty list) so the object sits at origin. Isaac Lab places it using the
    world-space transform from sampled_targets.json.

    defaultPrim is set to "root" so Isaac Lab's UsdFileCfg can reference the prim.

    Args:
        out_path: Destination wrapper USD file path.
        composed_scene_rel: Relative path from out_path's directory to composed_scene.usd.
        all_world_child_paths: All /root/world/* prim paths (to deactivate non-target siblings).
        target: The target PrimInfo (only target.prim_path is kept active).
        up_axis: Stage up axis string (e.g. "Z").
        meters_per_unit: Stage metres-per-unit value.
    """
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    stage.GetRootLayer().defaultPrim = "root"
    stage.GetRootLayer().subLayerPaths.append(composed_scene_rel)

    # Deactivate all world children except the target
    for path in all_world_child_paths:
        if path != target.prim_path:
            stage.OverridePrim(path).SetActive(False)

    # Reset target transform to origin: empty xformOpOrder means identity transform.
    # The existing xformOp:translate/orient/scale attributes from the sublayer are
    # ignored when xformOpOrder is overridden to [].
    target_over = stage.OverridePrim(target.prim_path)
    target_over.SetActive(True)
    UsdGeom.Xformable(target_over).SetXformOpOrder([])

    stage.Save()


def write_all_targets_json(
    out_path: Path,
    scene_id: str,
    objects: list[PrimInfo],
) -> None:
    """Write all_targets.json for one scene.

    Lists all objects selected during preprocessing (up to max_targets).
    At runtime the env samples K movable targets from this list; the rest
    are placed back as static collision.

    Args:
        out_path: Destination file path.
        scene_id: Scene identifier string.
        objects: All extracted PrimInfo objects.
    """
    data = {
        "scene_id": scene_id,
        "n_objects": len(objects),
        "objects": [asdict(o) for o in objects],
    }
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)


def write_scene_manifest(
    out_path: Path,
    scene_results: list[dict[str, str]],
) -> None:
    """Write scene_manifest.json compatible with assets.load_manifest().

    Each entry in "scenes" is one navigable scene:
      - "id":          scene identifier
      - "usd":         relative path to background.usd  (popped by load_manifest)
      - "all_targets": relative path to all_targets.json (stored in AssetEntry.meta)

    Paths are relative to the dataset directory (the manifest's own directory).
    """
    manifest = {
        "scenes": [
            {
                "id": r["id"],
                "usd": r["background_usd"],
                "all_targets": r["all_targets_json"],
            }
            for r in scene_results
        ]
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# Per-scene orchestration
# ──────────────────────────────────────────────────────────────────────────────


def process_scene(
    dataset_dir: Path,
    scene_id: str,
    sampleable_cats: set[str],
    max_targets: int,
    seed: int,
) -> dict[str, str]:
    """Preprocess one internscenes scene.

    Args:
        dataset_dir: Root directory of the dataset split.
        scene_id: Scene identifier, e.g. "livingroom/7209".
        sampleable_cats: Sampleable category names for this scene.
        max_targets: Max number of targets to sample.
        seed: RNG seed.

    Returns:
        Dict with "id", "background_usd", "targets_json" relative to dataset_dir.
    """
    scene_dir = dataset_dir / scene_id
    composed_name = "composed_scene.usd"
    usd_path = scene_dir / composed_name

    print(f"  Parsing prims: {usd_path}")
    all_prims = parse_sampleable_prims(usd_path, sampleable_cats)
    print(f"  Found {len(all_prims)} sampleable instances across {len(sampleable_cats)} categories")

    rng = random.Random(seed)
    prim_dicts = [asdict(p) for p in all_prims]
    sampled_dicts = sample_targets(prim_dicts, max_targets, rng)
    sampled = [PrimInfo(**d) for d in sampled_dicts]
    print(f"  Sampled {len(sampled)} targets (max={max_targets})")

    # Read source stage metadata once
    src_stage = Usd.Stage.Open(str(usd_path))
    up_axis = UsdGeom.GetStageUpAxis(src_stage)
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(src_stage)
    all_world_paths = _get_all_world_child_paths(usd_path)

    # Write background.usd
    bg_path = scene_dir / "background.usd"
    write_background_usd(bg_path, composed_name, [p.prim_path for p in sampled])
    print(f"  Wrote {bg_path}")

    # Write per-target wrapper USDs
    objects_dir = scene_dir / "objects"
    objects_dir.mkdir(exist_ok=True)
    for target in sampled:
        wrapper_path = scene_dir / target.source_usd  # objects/{id}.usd
        write_object_wrapper_usd(
            wrapper_path,
            composed_scene_rel="../composed_scene.usd",
            all_world_child_paths=all_world_paths,
            target=target,
            up_axis=up_axis,
            meters_per_unit=meters_per_unit,
        )
    print(f"  Wrote {len(sampled)} object wrappers in {objects_dir}")

    # Write all_targets.json
    tgt_path = scene_dir / "all_targets.json"
    write_all_targets_json(tgt_path, scene_id, sampled)
    print(f"  Wrote {tgt_path}")

    return {
        "id": scene_id,
        "background_usd": f"{scene_id}/background.usd",
        "all_targets_json": f"{scene_id}/all_targets.json",
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="InternScenes-Gen scene preprocessor")
    parser.add_argument(
        "--dataset-dir", required=True, type=Path,
        help="Root directory of the internscenes-gen dataset split to process.",
    )
    parser.add_argument(
        "--sampleable-json", required=True, type=Path,
        help="Path to sampleable_per_scene.json from the object sampler.",
    )
    parser.add_argument(
        "--max-targets", type=int, default=20,
        help="Maximum number of objects to extract per scene (default: 20). "
             "Runtime env samples K movable targets from these; the rest are static.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--scene-id", default=None,
        help="Process only this scene ID (e.g. 'livingroom/7209'). Omit for all.",
    )
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir.resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset-dir not found: {dataset_dir}")

    with open(args.sampleable_json) as f:
        sampleable_data = json.load(f)
    per_scene: dict[str, dict] = sampleable_data["per_scene"]

    scene_ids = [args.scene_id] if args.scene_id else list(per_scene.keys())
    available = [sid for sid in scene_ids if (dataset_dir / sid).exists()]
    skipped = set(scene_ids) - set(available)
    if skipped:
        print(f"Skipping {len(skipped)} scene(s) not found under {dataset_dir}: {sorted(skipped)}")

    scene_results: list[dict[str, str]] = []
    for scene_id in available:
        print(f"\n[{scene_id}]")
        cats = set(per_scene[scene_id]["sampleable_categories"])
        result = process_scene(dataset_dir, scene_id, cats, args.max_targets, args.seed)
        scene_results.append(result)

    if not args.scene_id:
        manifest_path = dataset_dir / "scene_manifest.json"
        write_scene_manifest(manifest_path, scene_results)
        print(f"\nWrote manifest: {manifest_path}")

    print(f"\nDone. Processed {len(scene_results)} scene(s).")


if __name__ == "__main__":
    main()
