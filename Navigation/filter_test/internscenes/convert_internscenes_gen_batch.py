#!/usr/bin/env python3
"""
Batch-convert InternScenes-Gen scenes to USD using compose_genscene.py.

This script reads a scene list JSON (produced by scene_list_internscenes_gen.py),
and for each entry runs:

    python compose_genscene.py \
        --scene-name <scene_id> \
        --layout-info-root <Layout_info_root> \
        --asset-library-root <Asset_Library_root> \
        --glb2usd-script <glb2usd.py> \
        --no-ceiling

It then updates the "flags.has_converted_usd" field for each scene and writes
the updated list back to disk.

Important:
- This script assumes you are already in the correct conda environment,
  e.g. `conda activate internscenes`.
- It does NOT modify any source code, only runs the existing compose_genscene.py.

Typical usage (for bathroom scenes):

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test

    # First, create a scene list (if not already done):
    # python scene_list_internscenes_gen.py --room-type bathroom --max-scenes 10
    #
    # Then run batch conversion:
    python convert_internscenes_gen_batch.py \\
        --scene-list internscenes_gen_scenes_bathroom.json
"""

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any


def load_scene_list(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Scene list JSON must be a list, got {type(data)}")
    return data


def run_compose_for_scene(
    compose_script: Path,
    scene_id: str,
    layout_info_root: Path,
    asset_library_root: Path,
    glb2usd_script: Path,
    extra_args: List[str] | None = None,
) -> int:
    """
    Run compose_genscene.py for a single scene.

    Returns the subprocess return code.
    """
    cmd: List[str] = [
        "python",
        str(compose_script),
        "--scene-name",
        scene_id,
        "--layout-info-root",
        str(layout_info_root),
        "--asset-library-root",
        str(asset_library_root),
        "--glb2usd-script",
        str(glb2usd_script),
        "--no-ceiling",
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n[convert] Running:\n  {' '.join(cmd)}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.stdout:
        print("[convert] stdout:")
        print(result.stdout.rstrip())
    if result.stderr:
        print("[convert] stderr:")
        print(result.stderr.rstrip())

    if result.returncode != 0:
        print(f"[convert] ERROR: compose_genscene.py exited with code {result.returncode} for scene {scene_id}")
    else:
        print(f"[convert] OK: compose_genscene.py finished for scene {scene_id}")

    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-convert InternScenes-Gen scenes to USD using compose_genscene.py"
    )
    parser.add_argument(
        "--scene-list",
        type=str,
        required=True,
        help="Path to scene list JSON (output of scene_list_internscenes_gen.py).",
    )
    parser.add_argument(
        "--compose-script",
        type=str,
        default="/home/user/jingwen/SpatialGym/Navigation/data_converter/datasets/internscenes/compose_genscene.py",
        help="Path to compose_genscene.py.",
    )
    parser.add_argument(
        "--layout-info-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info",
        help="Path to InternScenes_Gen/Layout_info root.",
    )
    parser.add_argument(
        "--asset-library-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library",
        help="Path to InternScenes_Gen/Asset_Library root.",
    )
    parser.add_argument(
        "--glb2usd-script",
        type=str,
        default="/home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py",
        help="Path to Blender glb2usd.py script.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output JSON path for updated scene list. "
            "Default: overwrite the input --scene-list file."
        ),
    )

    args = parser.parse_args()

    scene_list_path = Path(args.scene_list).resolve()
    compose_script = Path(args.compose_script).resolve()
    layout_info_root = Path(args.layout_info_root).resolve()
    asset_library_root = Path(args.asset_library_root).resolve()
    glb2usd_script = Path(args.glb2usd_script).resolve()

    if not scene_list_path.exists():
        raise FileNotFoundError(f"Scene list not found: {scene_list_path}")
    if not compose_script.exists():
        raise FileNotFoundError(f"compose_genscene.py not found: {compose_script}")

    scenes = load_scene_list(scene_list_path)

    # Run conversion for each scene
    for entry in scenes:
        scene_id = entry.get("scene_id")
        if not scene_id:
            print("[convert] Skipping entry without scene_id.")
            continue

        flags = entry.get("flags", {})
        has_layout = flags.get("has_layout", False)
        has_structuremesh = flags.get("has_structuremesh", False)
        has_converted_flag = flags.get("has_converted_usd", False)

        converted_usd_path_str = entry.get("converted_usd_path")
        converted_usd_path = Path(converted_usd_path_str) if converted_usd_path_str else None
        converted_usd_exists = converted_usd_path.exists() if converted_usd_path else False

        if not has_layout or not has_structuremesh:
            print(f"[convert] Skipping {scene_id}: has_layout={has_layout}, has_structuremesh={has_structuremesh}")
            continue

        # If USD already exists and flag is true, skip recomputing to avoid redundant work.
        if has_converted_flag and converted_usd_exists:
            print("\n" + "=" * 80)
            print(f"[convert] Skipping scene (USD already exists): {scene_id}")
            print(f"[convert] Existing USD: {converted_usd_path_str}")
            print("=" * 80)
            continue

        print("\n" + "=" * 80)
        print(f"[convert] Converting scene: {scene_id}")
        print("=" * 80)

        ret = run_compose_for_scene(
            compose_script=compose_script,
            scene_id=scene_id,
            layout_info_root=layout_info_root,
            asset_library_root=asset_library_root,
            glb2usd_script=glb2usd_script,
        )

        # Update flag based on actual file existence regardless of return code
        if converted_usd_path:
            new_flag = converted_usd_path.exists()
        else:
            new_flag = False

        if "flags" not in entry or not isinstance(entry["flags"], dict):
            entry["flags"] = {}
        entry["flags"]["has_converted_usd"] = new_flag

        if new_flag:
            print(f"[convert] ✓ USD exists: {converted_usd_path_str}")
        else:
            print(f"[convert] ⚠ USD does not exist (expected at {converted_usd_path_str})")

    # Decide output path
    if args.output:
        output_path = Path(args.output).resolve()
    else:
        output_path = scene_list_path  # overwrite input

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(scenes, f, indent=2)

    print(f"\n[convert] Wrote updated scene list to {output_path}")


if __name__ == "__main__":
    main()

