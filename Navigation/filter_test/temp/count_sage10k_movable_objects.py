#!/usr/bin/env python3
"""
Count movable objects for SAGE-10k scenes using converted/rigid_object_property_dict.json.

Definition used here:
- movable object = an entry with "static": false
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Count movable-object statistics for SAGE-10k scenes.")
    parser.add_argument(
        "--scenes-root",
        type=str,
        default=str(DEFAULT_SCENES_ROOT),
        help="Root directory containing SAGE-10k scene folders.",
    )
    args = parser.parse_args()

    scenes_root = Path(args.scenes_root).expanduser().resolve()
    if not scenes_root.is_dir():
        raise RuntimeError(f"Scenes root not found: {scenes_root}")

    counts: list[tuple[str, int]] = []
    missing: list[str] = []

    for scene_dir in sorted([p for p in scenes_root.iterdir() if p.is_dir()]):
        prop_path = scene_dir / "converted" / "rigid_object_property_dict.json"
        if not prop_path.exists():
            missing.append(scene_dir.name)
            continue

        data = json.loads(prop_path.read_text(encoding="utf-8"))
        movable_count = sum(1 for item in data.values() if not item.get("static", True))
        counts.append((scene_dir.name, movable_count))

    values = [count for _, count in counts]
    if not values:
        raise RuntimeError("No rigid_object_property_dict.json files found.")

    min_value = min(values)
    max_value = max(values)
    min_scenes = [name for name, count in counts if count == min_value]
    max_scenes = [name for name, count in counts if count == max_value]

    print(f"scenes_root={scenes_root}")
    print(f"total_scene_dirs={len([p for p in scenes_root.iterdir() if p.is_dir()])}")
    print(f"scene_count_with_metadata={len(counts)}")
    print(f"missing_metadata_count={len(missing)}")
    print(f"mean={sum(values) / len(values):.4f}")
    print(f"median={statistics.median(values)}")
    print(f"min={min_value}")
    print(f"max={max_value}")
    print("min_scenes=" + ", ".join(min_scenes))
    print("max_scenes=" + ", ".join(max_scenes))

    if missing:
        print("missing_metadata_scenes=" + ", ".join(missing))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
