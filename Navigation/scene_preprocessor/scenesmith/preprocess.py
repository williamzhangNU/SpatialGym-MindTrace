"""SceneSmith scene preprocessor.

Each scene has:
  - mujoco/usd/scene_scene_{id}.usda  — full scene USD exported from MuJoCo
  - combined_house/house.dmd.yaml      — authoritative manipuland list (Drake Model Description)
  - room_*/generated_assets/manipuland/sdf/{asset}_{ts}/{asset}.{sdf,gltf}

We:
  1. Parse house.dmd.yaml to identify sampleable manipuland instances.
  2. Open scene USDA, read world-frame xformOps from each manipuland prim.
  3. Sample up to max_targets with category-priority round-robin.
  4. Write background.usd — sublayers scene USDA, deactivates sampled manipuland prims.
  5. Write objects/{model_name}.usd — minimal USD wrapper referencing the GLTF visual.
  6. Write all_targets.json — selected objects with world-space transforms.
  7. Write scene_manifest.json — dataset-level manifest.

Usage:
    python preprocess.py \\
        --dataset-dir /home/user/jingwen/Data/test_subset/scenesmith \\
        [--max-targets 20] [--seed 42] [--scene-id house/scene_047]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote
import random

_PREPROCESSOR_DIR = Path(__file__).parent.parent
if str(_PREPROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(_PREPROCESSOR_DIR))

from common.sampling import sample_targets  # noqa: E402

try:
    import yaml
except ImportError as e:
    print("Missing dependency: pip install pyyaml", file=sys.stderr)
    raise SystemExit(1) from e

from pxr import Usd, UsdGeom  # noqa: E402

# Regex to strip trailing _{10-digit-timestamp} from asset folder names
_TIMESTAMP_RE = re.compile(r"_\d{9,11}$")


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class PrimInfo:
    """All data needed to place a target object in Isaac Lab."""

    id: str                   # model_name, e.g. "hallway_potted_succulent_plant_0"
    category: str             # semantic name, e.g. "potted_succulent_plant"
    prim_path: str            # USD path in scene USDA, e.g. "/scene_scene_047/Geometry/..."
    source_usd: str           # wrapper USD relative to scene dir, e.g. "objects/....usd"
    translate: list[float]    # [x, y, z] in metres, world frame
    orient_wxyz: list[float]  # [w, x, y, z]
    scale: list[float]        # [sx, sy, sz]


# ──────────────────────────────────────────────────────────────────────────────
# DMD parsing helpers (ported from object_sampler/scenesmith/list_manipulands_from_dmd.py)
# ──────────────────────────────────────────────────────────────────────────────


def _parse_dmd_directives(dmd_path: Path) -> list[dict[str, Any]]:
    text = dmd_path.read_text(encoding="utf-8", errors="replace")

    def angle_axis_constructor(loader: yaml.SafeLoader, node: yaml.Node) -> dict:
        return {"!AngleAxis": loader.construct_mapping(node)}

    yaml.SafeLoader.add_constructor("!AngleAxis", angle_axis_constructor)
    data = yaml.safe_load(text)
    return list(data.get("directives") or [])


def _package_uri_to_scene_relative(uri: str) -> str | None:
    """Convert 'package://scene/room_x/...' to 'room_x/...'."""
    u = uri.strip().strip("'\"")
    if not u.startswith("package://scene/"):
        return None
    return unquote(u[len("package://scene/"):].lstrip("/"))


def _semantic_name_from_sdf_dir(folder_name: str) -> str:
    """Strip timestamp suffix from asset folder name.

    E.g. 'potted_succulent_plant_1767836777' -> 'potted_succulent_plant'.
    """
    return _TIMESTAMP_RE.sub("", folder_name)


def list_manipulands(dmd_path: Path, scene_dir: Path) -> list[dict[str, str]]:
    """Parse house.dmd.yaml and return sampleable manipuland instances.

    Each entry contains:
      - model_name:            add_model name from DMD (e.g. 'hallway_potted_succulent_plant_0')
      - package_relative_path: SDF path relative to scene_dir
      - category:              semantic asset name (folder name minus timestamp)
      - gltf_relative_path:    GLTF path relative to scene_dir

    Args:
        dmd_path: Absolute path to house.dmd.yaml.
        scene_dir: Scene root directory (for resolving package:// URIs).

    Returns:
        List of instance dicts for all sampleable (non-welded) manipulands.
    """
    directives = _parse_dmd_directives(dmd_path)
    results: list[dict[str, str]] = []
    skip_next = False

    for i, directive in enumerate(directives):
        if not isinstance(directive, dict) or len(directive) != 1:
            skip_next = False
            continue
        kind = next(iter(directive.keys()))
        payload = directive[kind]

        if kind != "add_model":
            skip_next = False
            continue

        file_s = str(payload.get("file", "")).strip().strip("'\"")
        if "/generated_assets/manipuland/" not in file_s.replace("\\", "/").lower():
            skip_next = False
            continue

        # Skip if next directive welds this model (then it's static, not sampleable)
        if i + 1 < len(directives):
            next_d = directives[i + 1]
            if isinstance(next_d, dict) and "add_weld" in next_d:
                weld = next_d["add_weld"]
                child = str(weld.get("child", ""))
                model_name_check = str(payload.get("name", ""))
                if child.startswith(model_name_check + "::"):
                    continue

        model_name = str(payload.get("name", ""))
        pkg_rel = _package_uri_to_scene_relative(file_s)
        if pkg_rel is None:
            continue

        sdf_path = scene_dir / pkg_rel
        if not sdf_path.exists():
            continue

        # Asset folder name (second-to-last path component of sdf dir)
        asset_folder = Path(pkg_rel).parent.name
        category = _semantic_name_from_sdf_dir(asset_folder)
        gltf_rel = str(Path(pkg_rel).with_suffix(".gltf"))

        results.append({
            "model_name": model_name,
            "package_relative_path": pkg_rel,
            "category": category,
            "gltf_relative_path": gltf_rel,
        })

    return results


# ──────────────────────────────────────────────────────────────────────────────
# USD transform extraction
# ──────────────────────────────────────────────────────────────────────────────


def parse_sampleable_prims(
    usda_path: Path,
    instances: list[dict[str, str]],
    scene_name: str,
) -> list[PrimInfo]:
    """Open scene USDA and read world-frame xformOps for each manipuland instance.

    Prim paths follow the pattern: /scene_{scene_name}/Geometry/{model_name}.

    Args:
        usda_path: Absolute path to scene_scene_{id}.usda.
        instances: List of manipuland instance dicts from list_manipulands().
        scene_name: Scene directory name (e.g. 'scene_047') for prim path construction.

    Returns:
        List of PrimInfo for every instance whose prim is found in the stage.
    """
    stage = Usd.Stage.Open(str(usda_path))
    default_prim_name = f"scene_{scene_name}"
    geometry_scope = f"/{default_prim_name}/Geometry"

    results: list[PrimInfo] = []
    for inst in instances:
        model_name = inst["model_name"]
        prim_path = f"{geometry_scope}/{model_name}"
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            print(f"    WARNING: prim not found: {prim_path}")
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
            id=model_name,
            category=inst["category"],
            prim_path=prim_path,
            source_usd=f"objects/{model_name}.usd",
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
    usda_rel: str,
    target_prim_paths: list[str],
    up_axis: str,
    meters_per_unit: float,
) -> None:
    """Write a USD that sublayers the scene USDA with sampled manipuland prims deactivated.

    Args:
        out_path: Destination path for background.usd (scene root dir).
        usda_rel: Relative path from out_path's directory to scene_scene_XXX.usda.
        target_prim_paths: USD prim paths of sampled manipulands to deactivate.
        up_axis: Stage up axis string.
        meters_per_unit: Stage metres-per-unit value.
    """
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    stage.GetRootLayer().subLayerPaths.append(f"./{usda_rel}")

    for prim_path in target_prim_paths:
        stage.OverridePrim(prim_path).SetActive(False)

    stage.Save()


def write_object_wrapper_usd(
    out_path: Path,
    gltf_rel_from_objects: str,
    up_axis: str,
    meters_per_unit: float,
) -> None:
    """Write a minimal USD wrapper that references a GLTF visual mesh.

    The object sits at the origin; Isaac Lab places it using the world-space
    transform from all_targets.json.  defaultPrim is 'root' so UsdFileCfg can
    reference it without specifying a prim path.

    Args:
        out_path: Destination wrapper USD file path (inside objects/ dir).
        gltf_rel_from_objects: Relative path from out_path's directory to the GLTF file.
        up_axis: Stage up axis string.
        meters_per_unit: Stage metres-per-unit value.
    """
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    stage.GetRootLayer().defaultPrim = "root"

    root_prim = stage.DefinePrim("/root", "Xform")
    obj_prim = stage.DefinePrim("/root/object", "Xform")
    obj_prim.GetReferences().AddReference(gltf_rel_from_objects)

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
        objects: All sampled PrimInfo objects.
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

    Each entry in 'scenes' is one navigable scene:
      - 'id':          scene identifier
      - 'usd':         relative path to background.usd
      - 'all_targets': relative path to all_targets.json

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
    max_targets: int,
    seed: int,
) -> dict[str, str]:
    """Preprocess one SceneSmith scene.

    Args:
        dataset_dir: Root directory of the scenesmith dataset split.
        scene_id: Scene identifier, e.g. 'house/scene_047'.
        max_targets: Max number of targets to sample.
        seed: RNG seed.

    Returns:
        Dict with 'id', 'background_usd', 'all_targets_json' relative to dataset_dir.
    """
    scene_dir = dataset_dir / scene_id
    scene_name = scene_dir.name  # e.g. 'scene_047'
    usda_name = f"scene_{scene_name}.usda"
    usda_path = scene_dir / "mujoco" / "usd" / usda_name
    dmd_path = scene_dir / "combined_house" / "house.dmd.yaml"

    if not usda_path.exists():
        raise FileNotFoundError(f"Scene USDA not found: {usda_path}")
    if not dmd_path.exists():
        raise FileNotFoundError(f"DMD YAML not found: {dmd_path}")

    # Parse manipuland instances from DMD
    print(f"  Parsing DMD: {dmd_path}")
    instances = list_manipulands(dmd_path, scene_dir)
    print(f"  Found {len(instances)} manipuland instances")

    # Read xformOps from scene USDA
    print(f"  Opening USD: {usda_path}")
    src_stage = Usd.Stage.Open(str(usda_path))
    up_axis = UsdGeom.GetStageUpAxis(src_stage)
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(src_stage)

    all_prims = parse_sampleable_prims(usda_path, instances, scene_name)
    print(f"  Resolved {len(all_prims)} prims with transforms")

    # Round-robin sampling
    rng = random.Random(seed)
    prim_dicts = [asdict(p) for p in all_prims]
    sampled_dicts = sample_targets(prim_dicts, max_targets, rng)
    sampled = [PrimInfo(**d) for d in sampled_dicts]
    print(f"  Sampled {len(sampled)} targets (max={max_targets})")

    # Write background.usd
    bg_path = scene_dir / "background.usd"
    usda_rel = f"mujoco/usd/{usda_name}"
    write_background_usd(
        bg_path,
        usda_rel,
        [p.prim_path for p in sampled],
        up_axis,
        meters_per_unit,
    )
    print(f"  Wrote {bg_path}")

    # Write per-target GLTF wrapper USDs
    objects_dir = scene_dir / "objects"
    objects_dir.mkdir(exist_ok=True)

    # Build a lookup: model_name -> gltf_relative_path (from scene_dir)
    gltf_by_model = {inst["model_name"]: inst["gltf_relative_path"] for inst in instances}

    for target in sampled:
        gltf_scene_rel = gltf_by_model.get(target.id)
        if gltf_scene_rel is None:
            print(f"    WARNING: no GLTF path for {target.id}, skipping wrapper")
            continue
        gltf_abs = scene_dir / gltf_scene_rel
        if not gltf_abs.exists():
            print(f"    WARNING: GLTF not found: {gltf_abs}, skipping wrapper")
            continue
        # Relative path from objects/ dir to the GLTF
        gltf_rel_from_objects = f"../{gltf_scene_rel}"
        wrapper_path = scene_dir / target.source_usd
        write_object_wrapper_usd(wrapper_path, gltf_rel_from_objects, up_axis, meters_per_unit)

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


def _find_scene_ids(dataset_dir: Path) -> list[str]:
    """Find all SceneSmith scenes by locating house.dmd.yaml files.

    Returns scene IDs relative to dataset_dir, e.g. ['house/scene_047', ...].
    """
    scene_ids: list[str] = []
    for dmd in sorted(dataset_dir.rglob("combined_house/house.dmd.yaml")):
        scene_dir = dmd.parent.parent
        scene_id = str(scene_dir.relative_to(dataset_dir))
        scene_ids.append(scene_id)
    return scene_ids


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="SceneSmith scene preprocessor")
    parser.add_argument(
        "--dataset-dir", required=True, type=Path,
        help="Root directory of the scenesmith dataset split (contains house/ and room/).",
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
        help="Process only this scene ID (e.g. 'house/scene_047'). Omit for all.",
    )
    args = parser.parse_args()

    dataset_dir: Path = args.dataset_dir.resolve()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset-dir not found: {dataset_dir}")

    if args.scene_id:
        scene_ids = [args.scene_id]
    else:
        scene_ids = _find_scene_ids(dataset_dir)
        print(f"Found {len(scene_ids)} scene(s): {scene_ids}")

    available = [sid for sid in scene_ids if (dataset_dir / sid).exists()]
    skipped = set(scene_ids) - set(available)
    if skipped:
        print(f"Skipping {len(skipped)} scene(s) not found: {sorted(skipped)}")

    scene_results: list[dict[str, str]] = []
    for scene_id in available:
        print(f"\n[{scene_id}]")
        result = process_scene(dataset_dir, scene_id, args.max_targets, args.seed)
        scene_results.append(result)

    if not args.scene_id:
        manifest_path = dataset_dir / "scene_manifest.json"
        write_scene_manifest(manifest_path, scene_results)
        print(f"\nWrote manifest: {manifest_path}")

    print(f"\nDone. Processed {len(scene_results)} scene(s).")


if __name__ == "__main__":
    main()
