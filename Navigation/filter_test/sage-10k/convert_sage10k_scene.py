#!/usr/bin/env python3
"""
Convert a single SAGE-10k scene into per-part USD files and a composed USDA.

Pipeline:
1. Find layout_*.json in the scene folder
2. Run the official SAGE-10k USD exporter into <scene_dir>/converted
3. Remove generated ceiling parts from <scene_dir>/converted
4. Compose the remaining part USDs into <scene_dir>/scene_composed.usda
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Iterable, List

DEFAULT_ISAAC_PYTHON = "/home/user/isaacsim/python.sh"
DEFAULT_SAGE10K_ROOT = "/home/user/jingwen/Data/scene_assets/SAGE-10k"


def find_layout_json(scene_dir: Path) -> Path:
    candidates = sorted(scene_dir.glob("layout_*.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one layout_*.json in {scene_dir}, found {len(candidates)}"
        )
    return candidates[0]


def run_export_usd(
    isaac_python: Path,
    export_script: Path,
    layout_json: Path,
    converted_dir: Path,
) -> None:
    cmd = [
        str(isaac_python),
        str(export_script),
        str(layout_json),
        str(converted_dir),
    ]
    subprocess.run(cmd, check=True)


def iter_ceiling_files(converted_dir: Path) -> Iterable[Path]:
    for path in sorted(converted_dir.iterdir()):
        if not path.is_file():
            continue
        if not path.name.startswith("floor_"):
            continue
        if "_ceiling." not in path.name:
            continue
        if path.suffix.lower() not in {".usd", ".usdz"}:
            continue
        yield path


def remove_ceiling_files(converted_dir: Path) -> List[Path]:
    removed: List[Path] = []
    for path in iter_ceiling_files(converted_dir):
        path.unlink()
        removed.append(path)
    return removed


def find_part_usd_files(converted_dir: Path) -> List[Path]:
    files = []
    for path in sorted(converted_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() != ".usd":
            continue
        files.append(path.resolve())
    return files


def compose_scene(converted_dir: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_files = find_part_usd_files(converted_dir)
    if not part_files:
        raise RuntimeError(f"No part USD files found in {converted_dir}")

    rel_paths = [path.relative_to(output_path.parent.resolve()) for path in part_files]
    sublayers_text = ",\n".join(f'        @{path.as_posix()}@' for path in rel_paths)
    usda_text = f'''#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Z"
    subLayers = [
{sublayers_text}
    ]
)

def Xform "World"
{{
}}
'''
    output_path.write_text(usda_text, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert one SAGE-10k scene to USD/USDA without ceiling.")
    parser.add_argument(
        "--scene-dir",
        type=str,
        required=True,
        help="Path to a single SAGE-10k scene folder, e.g. scenes/20251213_020526_layout_84b703fb",
    )
    parser.add_argument(
        "--isaac-python",
        type=str,
        default=DEFAULT_ISAAC_PYTHON,
        help="Path to Isaac Sim python.sh.",
    )
    parser.add_argument(
        "--sage10k-root",
        type=str,
        default=DEFAULT_SAGE10K_ROOT,
        help="Path to the SAGE-10k root folder containing kits/export_usd.py.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="scene_composed.usda",
        help="Name of the composed USDA file written into the scene folder.",
    )
    parser.add_argument(
        "--converted-dir-name",
        type=str,
        default="converted",
        help="Subdirectory under the scene folder used for part USD outputs.",
    )
    parser.add_argument(
        "--skip-export-if-present",
        action="store_true",
        help="If part USD files already exist, skip re-running the official exporter.",
    )
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir).expanduser().resolve()
    isaac_python = Path(args.isaac_python).expanduser().resolve()
    sage10k_root = Path(args.sage10k_root).expanduser().resolve()
    export_script = sage10k_root / "kits" / "export_usd.py"
    output_path = scene_dir / args.output_name
    converted_dir = scene_dir / args.converted_dir_name

    if not scene_dir.is_dir():
        raise RuntimeError(f"Scene dir not found: {scene_dir}")
    if not isaac_python.exists():
        raise RuntimeError(f"Isaac Sim python.sh not found: {isaac_python}")
    if not export_script.exists():
        raise RuntimeError(f"Official export_usd.py not found: {export_script}")

    layout_json = find_layout_json(scene_dir)

    converted_dir.mkdir(parents=True, exist_ok=True)

    existing_part_usds = [p for p in converted_dir.iterdir() if p.is_file() and p.suffix.lower() == ".usd"]
    if args.skip_export_if_present and existing_part_usds:
        print(f"[sage10k] Skipping export because {len(existing_part_usds)} part USDs already exist.")
    else:
        print(f"[sage10k] Exporting part USDs from {layout_json.name}")
        run_export_usd(isaac_python, export_script, layout_json, converted_dir)

    removed = remove_ceiling_files(converted_dir)
    print(f"[sage10k] Removed ceiling files: {len(removed)}")
    for path in removed[:10]:
        print(f"  - {path.name}")
    if len(removed) > 10:
        print("  - ...")

    composed_path = compose_scene(converted_dir, output_path)
    print(f"[sage10k] Wrote composed scene: {composed_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
