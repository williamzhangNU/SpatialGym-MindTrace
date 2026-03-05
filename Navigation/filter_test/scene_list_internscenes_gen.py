#!/usr/bin/env python3
"""
List candidate InternScenes-Gen scenes for filtering / rendering.

This script scans the InternScenes-Gen Layout_info directory and writes a JSON
file with basic metadata for a subset of scenes of a given room type.

We only **inspect** the data here – no conversion or rendering happens in this
script. The output JSON can be consumed by later scripts for:
- USD composition (compose_genscene.py)
- rendering in Isaac Sim
- VLM-based scoring

Usage (example for 10 bathroom scenes):

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    python scene_list_internscenes_gen.py \\
        --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \\
        --room-type bathroom \\
        --max-scenes 10

By default this writes:
    internscenes_gen_scenes_bathroom.json
in the current directory.
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict


def find_scenes(
    layout_info_root: Path,
    room_type: str,
    max_scenes: int,
) -> List[Dict]:
    """
    Scan Layout_info for a given room_type and return up to max_scenes entries.

    Each entry contains:
    - scene_id: e.g. "bathroom/0"
    - dataset: "internscenes-gen"
    - room_type: e.g. "bathroom"
    - room_topology: currently always "single-room" for Gen data
    - layout_path: path to layout.json
    - structuremesh_path: path to StructureMesh/StructureMesh.glb (if exists)
    - converted_usd_path: expected composed_scene.usd path
    - flags: has_layout, has_structuremesh, has_converted_usd
    """
    scenes: List[Dict] = []

    room_dir = layout_info_root / room_type
    if not room_dir.exists() or not room_dir.is_dir():
        raise FileNotFoundError(f"Room type directory not found: {room_dir}")

    # scene subdirectories are immediate children (e.g. 0, 5000, 10000, ...)
    # we sort them for deterministic selection, then take the first max_scenes.
    scene_ids = sorted(
        [
            d.name
            for d in room_dir.iterdir()
            if d.is_dir()
        ]
    )

    if not scene_ids:
        raise RuntimeError(f"No scene subdirectories found under {room_dir}")

    if max_scenes > 0:
        scene_ids = scene_ids[:max_scenes]

    for sid in scene_ids:
        scene_rel = f"{room_type}/{sid}"

        layout_path = room_dir / sid / "layout.json"
        structuremesh_dir = room_dir / sid / "StructureMesh"
        structuremesh_path = structuremesh_dir / "StructureMesh.glb"

        has_layout = layout_path.exists()
        has_structuremesh = structuremesh_path.exists()

        # Expected converted USD path (composed by compose_genscene.py)
        converted_usd_path = (
            Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen")
            / "Converted"
            / room_type
            / sid
            / "composed_scene.usd"
        )
        has_converted_usd = converted_usd_path.exists()

        scenes.append(
            {
                "scene_id": scene_rel,
                "dataset": "internscenes-gen",
                "room_type": room_type,
                "room_topology": "single-room",
                "layout_path": str(layout_path),
                "structuremesh_path": str(structuremesh_path),
                "converted_usd_path": str(converted_usd_path),
                "flags": {
                    "has_layout": has_layout,
                    "has_structuremesh": has_structuremesh,
                    "has_converted_usd": has_converted_usd,
                },
            }
        )

    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List InternScenes-Gen scenes for a given room type."
    )
    parser.add_argument(
        "--layout-info-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info",
        help="Path to InternScenes_Gen/Layout_info root.",
    )
    parser.add_argument(
        "--room-type",
        type=str,
        default=None,
        help="Single room type (e.g. 'bathroom', 'livingroom'). Ignored if --room-types is set.",
    )
    parser.add_argument(
        "--room-types",
        type=str,
        nargs="+",
        default=None,
        help="Multiple room types; each gets up to --max-scenes-per-type. E.g. livingroom diningroom.",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=10,
        help="Maximum number of scenes when using single --room-type (default: 10, use <=0 for all).",
    )
    parser.add_argument(
        "--max-scenes-per-type",
        type=int,
        default=100,
        help="When using --room-types, max scenes per room type (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output JSON file path. "
            "Default: internscenes_gen_scenes_<room-type>.json or internscenes_gen_scenes_living_dining.json."
        ),
    )

    args = parser.parse_args()

    layout_info_root = Path(args.layout_info_root).resolve()

    if args.room_types:
        scenes = []
        for rt in args.room_types:
            n = args.max_scenes_per_type
            sub = find_scenes(layout_info_root, rt, n)
            scenes.extend(sub)
            print(f"  {rt}: {len(sub)} scenes")
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = Path.cwd() / "internscenes_gen_scenes_living_dining.json"
    elif args.room_type:
        room_type = args.room_type
        max_scenes = int(args.max_scenes)
        scenes = find_scenes(layout_info_root, room_type, max_scenes)
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = Path.cwd() / f"internscenes_gen_scenes_{room_type}.json"
    else:
        parser.error("Provide either --room-type or --room-types")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(scenes, f, indent=2)

    print(f"Wrote {len(scenes)} scenes to {output_path}")


if __name__ == "__main__":
    main()

