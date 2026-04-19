"""Generate a manifest JSON for camera relocalization scenes.

Scans a data directory for scenes that have been preprocessed
(walkable_cells.json + difficulty_scores.json), then writes a manifest.json
that the CameraRelocalizationEnv can consume at runtime.

Output format::

    {
      "scenes": [
        {
          "id": "kujiale_0003",
          "usd": "interioragent/kujiale_0003/kujiale_0003.usda",  // relative to manifest
          "dataset_type": "interioragent",
          "walkable_cells": "/abs/path/to/walkable_cells.json",
          "difficulty_scores": "/abs/path/to/difficulty_scores.json",
          "d1_count": 10908,
          "d2_count": 11447,
          "d3_count": 31701
        },
        ...
      ]
    }

Usage::

    python generate_camera_reloc_manifest.py \\
        --data-dir /home/user/jingwen/Data/test_subset \\
        -o /home/user/jingwen/Data/manifest.json

    # Only include scenes that have at least N difficulty-1 pairs:
    python generate_camera_reloc_manifest.py \\
        --data-dir /path/to/data \\
        -o manifest.json \\
        --min-d1 100 --min-d2 50 --min-d3 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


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


def find_all_scenes(data_dir: Path) -> list[tuple[Path, str]]:
    """Find all scenes with recognised dataset types under data_dir.

    Uses the same detection heuristics as batch_precompute.py:
    - interioragent: directory contains rooms.json
    - internscenes-gen: directory contains StructureMesh/boundary_points.json
    - scenesmith: directory contains room_geometry/ + combined_house/house.dmd.yaml
    """
    scenes: list[tuple[Path, str]] = []

    for p in sorted(data_dir.rglob("rooms.json")):
        scenes.append((p.parent, "interioragent"))

    for p in sorted(data_dir.rglob("StructureMesh/boundary_points.json")):
        scenes.append((p.parent.parent, "internscenes-gen"))

    for p in sorted(data_dir.rglob("room_geometry")):
        if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists():
            scenes.append((p.parent, "scenesmith"))

    # Deduplicate by scene_dir
    seen: set[Path] = set()
    unique: list[tuple[Path, str]] = []
    for sd, dt in scenes:
        if sd not in seen:
            seen.add(sd)
            unique.append((sd, dt))
    return unique


def build_entry(
    scene_dir: Path,
    dataset_type: str,
    manifest_dir: Path,
    min_counts: dict[str, int],
) -> dict | None:
    """Build a manifest entry dict for one scene, or None if it should be skipped.

    Args:
        scene_dir: Absolute path to the scene root directory.
        dataset_type: One of ``"interioragent"``, ``"internscenes-gen"``, ``"scenesmith"``.
        manifest_dir: Directory where the manifest file will be written (used for
            relative USD path computation).
        min_counts: Minimum pair counts per difficulty level to include the scene.
            Keys are ``"d1"``, ``"d2"``, ``"d3"``.

    Returns:
        Entry dict, or ``None`` if the scene should be skipped.
    """
    walkable_json = scene_dir / "walkable_cells.json"
    diff_json = scene_dir / "difficulty_scores.json"

    if not walkable_json.exists() or not diff_json.exists():
        return None

    usd = _find_usd(scene_dir, dataset_type)
    if usd is None:
        return None

    with open(diff_json) as f:
        diff_data = json.load(f)

    d_scores = diff_data.get("stats", {}).get("d_scores", {})
    d1 = int(d_scores.get("count_d1", 0))
    d2 = int(d_scores.get("count_d2", 0))
    d3 = int(d_scores.get("count_d3", 0))

    if d1 < min_counts["d1"] or d2 < min_counts["d2"] or d3 < min_counts["d3"]:
        return None

    # USD path relative to manifest dir so load_manifest can resolve it
    try:
        usd_rel = usd.relative_to(manifest_dir)
    except ValueError:
        usd_rel = usd  # fallback: absolute path (cross-drive or outside manifest dir)

    return {
        "id": scene_dir.name,
        "usd": str(usd_rel),
        "dataset_type": dataset_type,
        "walkable_cells": str(walkable_json.resolve()),
        "difficulty_scores": str(diff_json.resolve()),
        "d1_count": d1,
        "d2_count": d2,
        "d3_count": d3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate camera relocalization manifest JSON from a data directory.",
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="Root directory containing preprocessed scene data.",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path("manifest.json"),
        help="Output manifest JSON path (default: ./manifest.json).",
    )
    parser.add_argument(
        "--dataset-type", type=str, default=None,
        choices=["interioragent", "internscenes-gen", "scenesmith"],
        help="Include only scenes of this dataset type (default: all).",
    )
    parser.add_argument(
        "--min-d1", type=int, default=0,
        help="Minimum number of difficulty-1 pairs to include a scene (default: 0).",
    )
    parser.add_argument(
        "--min-d2", type=int, default=0,
        help="Minimum number of difficulty-2 pairs to include a scene (default: 0).",
    )
    parser.add_argument(
        "--min-d3", type=int, default=0,
        help="Minimum number of difficulty-3 pairs to include a scene (default: 0).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output = args.output.resolve()
    manifest_dir = output.parent
    manifest_dir.mkdir(parents=True, exist_ok=True)

    min_counts = {"d1": args.min_d1, "d2": args.min_d2, "d3": args.min_d3}

    all_scenes = find_all_scenes(data_dir)
    if args.dataset_type:
        all_scenes = [(sd, dt) for sd, dt in all_scenes if dt == args.dataset_type]

    print(f"Found {len(all_scenes)} scenes under {data_dir}")

    entries: list[dict] = []
    skipped = 0
    for scene_dir, dataset_type in all_scenes:
        entry = build_entry(scene_dir, dataset_type, manifest_dir, min_counts)
        if entry is None:
            print(f"  SKIP {scene_dir.relative_to(data_dir)} — missing files or below min counts")
            skipped += 1
            continue
        entries.append(entry)
        print(
            f"  {entry['id']} ({dataset_type})"
            f"  d1={entry['d1_count']}  d2={entry['d2_count']}  d3={entry['d3_count']}"
        )

    manifest = {"scenes": entries}
    with open(output, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{len(entries)} scenes written to {output}  ({skipped} skipped)")
    print(
        f"Total pairs:"
        f"  d1={sum(e['d1_count'] for e in entries)}"
        f"  d2={sum(e['d2_count'] for e in entries)}"
        f"  d3={sum(e['d3_count'] for e in entries)}"
    )


if __name__ == "__main__":
    main()
