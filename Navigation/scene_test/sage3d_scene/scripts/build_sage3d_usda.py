"""
Build SAGE-3D USDA scene file from USDZ + collision USD in a single scene folder.

Uses the official SAGE-3D builder (sage3d_usda_builder.py) with paths set so that:
- USDZ and collision are read from the given scene dir (e.g. .../SAGE-3D/0001_839920)
- Output USDA is written to the same scene dir (e.g. 839920.usda)

Expects in scene dir:
  - {scene_id}.usdz   (e.g. 839920.usdz; scene_id = stem, must be numeric)
  - {scene_id}_collision.usd

Repo: SAGE-3D_Official with Data/template.usda and Code/benchmark/scene_data/sage3d_usda_builder.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D_Official")
BUILDER_SCRIPT = REPO_DIR / "Code/benchmark/scene_data/sage3d_usda_builder.py"
TEMPLATE = REPO_DIR / "Data/template.usda"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build USDA for one SAGE-3D scene (USDZ + collision in same folder)."
    )
    parser.add_argument(
        "scene_dir",
        type=Path,
        nargs="?",
        default=Path("/home/user/jingwen/Data/scene_assets/SAGE-3D/0001_839920"),
        help="Scene folder containing <scene_id>.usdz and <scene_id>_collision.usd. Output USDA written here.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=REPO_DIR,
        help="SAGE-3D_Official repo root (template and builder script).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing USDA file.",
    )
    args = parser.parse_args()

    scene_dir = args.scene_dir.resolve()
    repo_dir = args.repo_dir.resolve()
    builder = repo_dir / "Code/benchmark/scene_data/sage3d_usda_builder.py"
    template = repo_dir / "Data/template.usda"

    if not scene_dir.is_dir():
        print(f"ERROR: Scene dir not found: {scene_dir}", file=sys.stderr)
        sys.exit(1)
    if not builder.is_file():
        print(f"ERROR: Builder script not found: {builder}", file=sys.stderr)
        sys.exit(1)
    if not template.is_file():
        print(f"ERROR: Template not found: {template}", file=sys.stderr)
        sys.exit(1)

    # Path templates: scene_dir contains 839920.usdz and 839920_collision.usd; builder uses scene_id = usdz stem
    usdz_path_tpl = str(scene_dir / "{scene_id}.usdz") + "[gauss.usda]"
    collision_path_tpl = str(scene_dir / "{scene_id}_collision.usd")

    cmd = [
        sys.executable,
        str(builder),
        "--usdz-dir", str(scene_dir),
        "--out-dir", str(scene_dir),
        "--template", str(template),
        "--base-id", "839920",
        "--expected-count", "1",
        "--usdz-placeholder", "@usdz_root[gauss.usda]@",
        "--usdz-path-template", usdz_path_tpl,
        "--collision-placeholder", "@collision_root@",
        "--collision-path-template", collision_path_tpl,
    ]
    if args.overwrite:
        cmd.append("--overwrite")

    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == "__main__":
    main()
