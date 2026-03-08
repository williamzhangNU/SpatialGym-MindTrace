#!/usr/bin/env python3
"""
Batch convert SAGE-10k scenes into per-part USD files plus scene_composed.usda.

This script scans the SAGE-10k scenes directory, finds scene folders with
layout_*.json, and runs the single-scene converter for each scene.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List


NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()
CONVERT_SCRIPT = NAV_ROOT / "filter_test/sage-10k/convert_sage10k_scene.py"


def run(cmd: List[str]) -> None:
    print(f"[batch-sage10k-convert] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(cmd)}")


def iter_scene_dirs(scenes_root: Path) -> Iterable[Path]:
    for entry in sorted(scenes_root.iterdir()):
        if not entry.is_dir():
            continue
        if list(entry.glob("layout_*.json")):
            yield entry


def process_scene(
    scene_dir: Path,
    skip_existing_usda: bool,
    skip_export_if_present: bool,
) -> None:
    composed_path = scene_dir / "scene_composed.usda"
    if skip_existing_usda and composed_path.exists():
        print(f"[batch-sage10k-convert] USDA already exists, skipping: {scene_dir.name}")
        return

    cmd = [
        sys.executable,
        str(CONVERT_SCRIPT),
        "--scene-dir",
        str(scene_dir),
    ]
    if skip_export_if_present:
        cmd.append("--skip-export-if-present")
    run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch convert SAGE-10k scenes into USDA without ceiling.")
    parser.add_argument(
        "--scenes-root",
        type=str,
        default=str(DEFAULT_SCENES_ROOT),
        help="Root directory containing SAGE-10k scene folders.",
    )
    parser.add_argument(
        "--scene-names",
        type=str,
        nargs="*",
        default=[],
        help="Optional specific scene folder names to convert.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index after scene discovery/filtering.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of scenes to convert after --start. 0 means no limit.",
    )
    parser.add_argument(
        "--skip-existing-usda",
        action="store_true",
        help="Skip scenes that already have scene_composed.usda.",
    )
    parser.add_argument(
        "--skip-export-if-present",
        action="store_true",
        help="If converted/*.usd already exist, skip re-running the official export step.",
    )

    args = parser.parse_args()

    scenes_root = Path(args.scenes_root).resolve()
    if not scenes_root.is_dir():
        raise RuntimeError(f"Scenes root not found: {scenes_root}")
    if not CONVERT_SCRIPT.exists():
        raise RuntimeError(f"Convert script not found: {CONVERT_SCRIPT}")

    scene_dirs = list(iter_scene_dirs(scenes_root))
    if args.scene_names:
        wanted = set(args.scene_names)
        scene_dirs = [p for p in scene_dirs if p.name in wanted]

    if args.start:
        scene_dirs = scene_dirs[args.start : ]
    if args.limit and args.limit > 0:
        scene_dirs = scene_dirs[: args.limit]

    print(f"[batch-sage10k-convert] Scenes root: {scenes_root}")
    print(f"[batch-sage10k-convert] Found {len(scene_dirs)} scene(s) to process")

    for scene_dir in scene_dirs:
        try:
            process_scene(
                scene_dir=scene_dir,
                skip_existing_usda=args.skip_existing_usda,
                skip_export_if_present=args.skip_export_if_present,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[batch-sage10k-convert] ERROR processing {scene_dir.name}: {exc}")


if __name__ == "__main__":
    main()
