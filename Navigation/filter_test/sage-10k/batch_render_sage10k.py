#!/usr/bin/env python3
"""
Batch render SAGE-10k scenes that already have scene_composed.usda.

Important batching behavior:
- `--start/--limit` are applied to the full sorted scene folder list
- within that slice, only scenes that already have scene_composed.usda are rendered

This keeps render batches aligned with convert batches.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Iterable, List


NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")
RENDER_SCRIPT = NAV_ROOT / "filter_test/sage-10k/render_sage10k_images.py"


def run(cmd: List[str]) -> None:
    print(f"[batch-sage10k] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(cmd)}")


def iter_scene_dirs(scenes_root: Path) -> Iterable[Path]:
    for entry in sorted(scenes_root.iterdir()):
        if not entry.is_dir():
            continue
        if list(entry.glob("layout_*.json")):
            yield entry


def render_outputs_exist(scene_dir: Path, renders_subdir: str) -> bool:
    render_dir = scene_dir / renders_subdir
    return (
        (render_dir / "top.png").exists()
        and (render_dir / "corner_ne.png").exists()
        and (render_dir / "corner_sw.png").exists()
        and (render_dir / "camera_poses.json").exists()
    )


def process_scene(
    scene_dir: Path,
    renders_subdir: str,
    width: int,
    height: int,
    skip_existing_renders: bool,
) -> None:
    composed_path = scene_dir / "scene_composed.usda"
    if not composed_path.exists():
        print(f"[batch-sage10k] scene_composed.usda missing, skipping: {scene_dir.name}")
        return

    if skip_existing_renders and render_outputs_exist(scene_dir, renders_subdir):
        print(f"[batch-sage10k] Render outputs already exist, skipping: {scene_dir.name}")
        return

    cmd = [
        str(ISAAC_PYTHON),
        str(RENDER_SCRIPT),
        "--scene-dir",
        str(scene_dir),
        "--renders-subdir",
        renders_subdir,
        "--width",
        str(width),
        "--height",
        str(height),
        "--headless",
    ]
    run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch render existing SAGE-10k scene_composed.usda scenes.")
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
        help="Optional specific scene folder names to render.",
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
        help="Maximum number of scenes to render after --start. 0 means no limit.",
    )
    parser.add_argument(
        "--renders-subdir",
        type=str,
        default="render",
        help="Render output subdirectory under each scene folder.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Render width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=768,
        help="Render height in pixels.",
    )
    parser.add_argument(
        "--skip-existing-renders",
        action="store_true",
        help="Skip scenes whose render outputs already exist.",
    )

    args = parser.parse_args()

    scenes_root = Path(args.scenes_root).resolve()
    if not scenes_root.is_dir():
        raise RuntimeError(f"Scenes root not found: {scenes_root}")
    if not ISAAC_PYTHON.exists():
        raise RuntimeError(f"Isaac Sim python.sh not found: {ISAAC_PYTHON}")
    if not RENDER_SCRIPT.exists():
        raise RuntimeError(f"Render script not found: {RENDER_SCRIPT}")

    scene_dirs = list(iter_scene_dirs(scenes_root))
    total_scene_dirs = len(scene_dirs)
    if args.scene_names:
        wanted = set(args.scene_names)
        scene_dirs = [p for p in scene_dirs if p.name in wanted]

    if args.start:
        scene_dirs = scene_dirs[args.start :]
    if args.limit and args.limit > 0:
        scene_dirs = scene_dirs[: args.limit]

    print(f"[batch-sage10k] Scenes root: {scenes_root}")
    print(f"[batch-sage10k] Total scene dirs with layout JSON: {total_scene_dirs}")
    print(f"[batch-sage10k] Batch slice size: {len(scene_dirs)}")

    for scene_dir in scene_dirs:
        try:
            process_scene(
                scene_dir=scene_dir,
                renders_subdir=args.renders_subdir,
                width=args.width,
                height=args.height,
                skip_existing_renders=args.skip_existing_renders,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[batch-sage10k] ERROR processing {scene_dir.name}: {exc}")


if __name__ == "__main__":
    main()
