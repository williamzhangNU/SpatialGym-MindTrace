"""Add room_count metadata to existing scene_manifest.json files.

Reads an existing ``scene_manifest.json`` (produced by each dataset's
``preprocess.py``), detects the number of rooms for every scene, and
writes back the manifest with an added ``meta.room_count`` field.

Room-count detection per dataset type
--------------------------------------
- **interioragent**: ``rooms.json`` in scene directory → ``len(rooms)``
- **scenesmith**: count ``room_*`` subdirectories (excluding ``room_geometry``)
- **internscenes-gen**: always 1 (single-room layouts)

Usage
-----
::

    python manifest_meta.py --dataset-dir /path/to/dataset --dataset-type interioragent
    python manifest_meta.py --dataset-dir /path/to/dataset --dataset-type scenesmith
    python manifest_meta.py --dataset-dir /path/to/dataset --dataset-type internscenes-gen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Room-count detectors
# ---------------------------------------------------------------------------

def _room_count_interioragent(scene_dir: Path) -> int:
    """Count rooms from ``rooms.json`` (array of room objects)."""
    rooms_json = scene_dir / "rooms.json"
    if not rooms_json.exists():
        raise FileNotFoundError(f"rooms.json not found in {scene_dir}")
    with open(rooms_json) as f:
        rooms = json.load(f)
    return len(rooms)


def _room_count_scenesmith(scene_dir: Path) -> int:
    """Count ``room_*`` subdirectories, excluding ``room_geometry``."""
    count = 0
    for d in sorted(scene_dir.iterdir()):
        if d.is_dir() and d.name.startswith("room_") and d.name != "room_geometry":
            count += 1
    return max(count, 1)  # at least 1


def _room_count_internscenes(scene_dir: Path) -> int:
    """InternScenes-Gen scenes are single-room layouts."""
    return 1


_DETECTORS: dict[str, callable] = {
    "interioragent": _room_count_interioragent,
    "scenesmith": _room_count_scenesmith,
    "internscenes-gen": _room_count_internscenes,
}


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def add_room_count_meta(
    manifest_path: Path,
    dataset_dir: Path,
    dataset_type: str,
) -> None:
    """Read manifest, add ``meta.room_count`` to each entry, write back."""
    detector = _DETECTORS.get(dataset_type)
    if detector is None:
        raise ValueError(
            f"Unknown dataset type '{dataset_type}'. "
            f"Supported: {list(_DETECTORS.keys())}"
        )

    with open(manifest_path) as f:
        manifest = json.load(f)

    scenes = manifest.get("scenes", [])
    for entry in scenes:
        # Resolve scene directory from the USD path
        usd_rel = entry.get("usd", "")
        scene_dir = (dataset_dir / usd_rel).parent
        if not scene_dir.is_dir():
            print(f"  [WARN] scene dir not found: {scene_dir} (id={entry.get('id')})")
            continue

        room_count = detector(scene_dir)
        meta = entry.get("meta", {})
        meta["room_count"] = room_count
        entry["meta"] = meta
        print(f"  {entry['id']}: room_count={room_count}")

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"Updated {manifest_path} ({len(scenes)} scenes)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add room_count metadata to scene_manifest.json",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Root directory of the dataset (contains scene_manifest.json)",
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        required=True,
        choices=list(_DETECTORS.keys()),
        help="Dataset type for room-count detection",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to scene_manifest.json (default: <dataset-dir>/scene_manifest.json)",
    )
    args = parser.parse_args()

    manifest_path = args.manifest or (args.dataset_dir / "scene_manifest.json")
    if not manifest_path.exists():
        parser.error(f"Manifest not found: {manifest_path}")

    add_room_count_meta(manifest_path, args.dataset_dir, args.dataset_type)


if __name__ == "__main__":
    main()
