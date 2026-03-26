"""InteriorAgent scene preprocessor.

Reads each scene USDA, samples sampleable objects with category-priority
round-robin, and writes per-scene outputs plus a dataset-level manifest:

  <scene_dir>/background.usd          original scene with sampled prims deactivated
  <scene_dir>/sampled_targets.json    selected objects with transforms
  <dataset_dir>/scene_manifest.json   manifest compatible with assets.load_manifest()

Usage:
    python preprocess.py \\
        --dataset-dir /home/user/jingwen/Data/test_subset/interioragent \\
        --sampleable-json .../object_sampler/interioragent/outputs/sampleable_per_scene.json \\
        [--max-targets 10] [--seed 42] [--scene-id kujiale_0003]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Allow importing from sibling common/ package when run as a script
_PREPROCESSOR_DIR = Path(__file__).parent.parent
if str(_PREPROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(_PREPROCESSOR_DIR))

from common.sampling import sample_targets  # noqa: E402

from pxr import Usd, UsdGeom  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class PrimInfo:
    """All data needed to place a target object in Isaac Lab."""

    id: str                   # e.g. "cabinet_0001"
    category: str             # e.g. "cabinet"
    prim_path: str            # USD path in original scene, e.g. "/Root/Meshes/bedroom/cabinet_0001"
    source_usd: str           # loadable USD relative to scene dir, e.g. "Meshes/cabinet_0001.usd"
    translate: list[float]    # [x, y, z] in scene units (metres)
    orient_wxyz: list[float]  # [w, x, y, z]
    scale: list[float]        # [sx, sy, sz]


# ──────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ──────────────────────────────────────────────────────────────────────────────


def _category_from_name(obj_name: str, sampleable_cats: set[str]) -> str | None:
    """Return the matching category if obj_name belongs to one, else None.

    Sorts categories by length (longest first) to avoid e.g. "table" matching
    before "table_lamp".
    """
    for cat in sorted(sampleable_cats, key=len, reverse=True):
        if obj_name.startswith(cat + "_") or obj_name == cat:
            return cat
    return None


def parse_sampleable_prims(usda_path: Path, sampleable_cats: set[str]) -> list[PrimInfo]:
    """Traverse a scene USDA and collect all sampleable prims with transforms.

    Args:
        usda_path: Absolute path to the scene USDA file.
        sampleable_cats: Sampleable category names for this scene.

    Returns:
        List of PrimInfo for every sampleable instance found.
    """
    stage = Usd.Stage.Open(str(usda_path))
    results: list[PrimInfo] = []

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Xform):
            continue
        # Only pick top-level object prims: /Root/Meshes/{room_scope}/{obj_name}
        # Deeper prims are content from referenced USD files, not scene-level instances.
        path_parts = prim.GetPath().pathString.split("/")
        if len(path_parts) != 5:
            continue
        obj_name = prim.GetName()
        category = _category_from_name(obj_name, sampleable_cats)
        if category is None:
            continue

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
            id=obj_name,
            category=category,
            prim_path=prim.GetPath().pathString,
            source_usd=f"Meshes/{obj_name}.usd",
            translate=translate,
            orient_wxyz=orient_wxyz,
            scale=scale,
        ))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Output writers
# ──────────────────────────────────────────────────────────────────────────────


def write_background_usd(
    out_path: Path,
    scene_usda_name: str,
    target_prim_paths: list[str],
) -> None:
    """Write a USD that sublayers the original scene with target prims deactivated.

    The override layer is minimal: only the sampled target prim paths receive
    active = false. All other geometry (walls, floors, static furniture) remains
    active and provides collision for the navigation agent.

    Args:
        out_path: Destination path for background.usd.
        scene_usda_name: Filename of the original USDA (e.g. "kujiale_0003.usda");
            resolved as a sibling of out_path.
        target_prim_paths: USD paths of prims to deactivate.
    """
    # Read upAxis and metersPerUnit from the original scene so background.usd
    # inherits the same stage metadata (root layer metadata takes precedence over sublayers).
    src_stage = Usd.Stage.Open(str(out_path.parent / scene_usda_name))
    up_axis = UsdGeom.GetStageUpAxis(src_stage)
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(src_stage)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    stage.GetRootLayer().subLayerPaths.append(f"./{scene_usda_name}")

    for prim_path in target_prim_paths:
        over_prim = stage.OverridePrim(prim_path)
        over_prim.SetActive(False)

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

    Args:
        out_path: Destination file path (dataset_root/scene_manifest.json).
        scene_results: List of dicts with keys "id", "background_usd",
            "all_targets_json"; values are paths relative to the dataset root.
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
    """Preprocess one interioragent scene.

    Args:
        dataset_dir: Root directory of the dataset (e.g. .../interioragent).
        scene_id: Scene name, must match subdirectory name (e.g. "kujiale_0003").
        sampleable_cats: Sampleable category names for this scene.
        max_targets: Max number of target objects to sample.
        seed: RNG seed.

    Returns:
        Dict with keys "id", "background_usd", "targets_json"; all path values
        are relative to dataset_dir for use in scene_manifest.json.
    """
    scene_dir = dataset_dir / scene_id
    usda_name = f"{scene_id}.usda"
    usda_path = scene_dir / usda_name

    print(f"  Parsing prims: {usda_path}")
    all_prims = parse_sampleable_prims(usda_path, sampleable_cats)
    print(f"  Found {len(all_prims)} sampleable instances across {len(sampleable_cats)} categories")

    rng = random.Random(seed)
    # sample_targets works on dicts; convert PrimInfo → dict and back
    prim_dicts = [asdict(p) for p in all_prims]
    sampled_dicts = sample_targets(prim_dicts, max_targets, rng)
    sampled = [PrimInfo(**d) for d in sampled_dicts]
    print(f"  Sampled {len(sampled)} objects (max={max_targets})")

    # Write background.usd
    bg_path = scene_dir / "background.usd"
    write_background_usd(bg_path, usda_name, [p.prim_path for p in sampled])
    print(f"  Wrote {bg_path}")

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
    parser = argparse.ArgumentParser(description="InteriorAgent scene preprocessor")
    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
        help="Root directory of the interioragent dataset split to process.",
    )
    parser.add_argument(
        "--sampleable-json",
        required=True,
        type=Path,
        help="Path to sampleable_per_scene.json from the object sampler.",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=20,
        help="Maximum number of objects to extract per scene (default: 20). "
             "Runtime env samples K movable targets from these; the rest are static.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--scene-id",
        default=None,
        help="Process only this scene ID. Omit to process all scenes in sampleable-json.",
    )
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir.resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset-dir not found: {dataset_dir}")

    with open(args.sampleable_json) as f:
        sampleable_data = json.load(f)
    per_scene: dict[str, dict] = sampleable_data["per_scene"]

    scene_ids = [args.scene_id] if args.scene_id else list(per_scene.keys())
    # Filter to scenes that exist under dataset_dir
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

    # Write manifest only when processing multiple scenes (or all)
    if not args.scene_id:
        manifest_path = dataset_dir / "scene_manifest.json"
        write_scene_manifest(manifest_path, scene_results)
        print(f"\nWrote manifest: {manifest_path}")

    print(f"\nDone. Processed {len(scene_results)} scene(s).")


if __name__ == "__main__":
    main()
