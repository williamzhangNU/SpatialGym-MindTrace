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


def parse_scene_id(scene_dir: Path) -> str:
    numeric_usdz = sorted([p for p in scene_dir.glob("*.usdz") if p.stem.isdigit()])
    if len(numeric_usdz) != 1:
        raise FileNotFoundError(
            f"Expected exactly one numeric .usdz in {scene_dir}, found {len(numeric_usdz)}."
        )
    scene_id = numeric_usdz[0].stem
    collision_path = scene_dir / f"{scene_id}_collision.usd"
    if not collision_path.is_file():
        raise FileNotFoundError(f"Collision USD not found: {collision_path}")
    return scene_id


def build_scene_usda(scene_dir: Path, repo_dir: Path = REPO_DIR, overwrite: bool = False) -> int:
    scene_dir = scene_dir.resolve()
    repo_dir = repo_dir.resolve()
    builder = repo_dir / "Code/benchmark/scene_data/sage3d_usda_builder.py"
    template = repo_dir / "Data/template.usda"

    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Scene dir not found: {scene_dir}")
    if not builder.is_file():
        raise FileNotFoundError(f"Builder script not found: {builder}")
    if not template.is_file():
        raise FileNotFoundError(f"Template not found: {template}")

    scene_id = parse_scene_id(scene_dir)

    # scene_dir contains <scene_id>.usdz and <scene_id>_collision.usd.
    usdz_path_tpl = str(scene_dir / "{scene_id}.usdz") + "[gauss.usda]"
    collision_path_tpl = str(scene_dir / "{scene_id}_collision.usd")

    cmd = [
        sys.executable,
        str(builder),
        "--usdz-dir", str(scene_dir),
        "--out-dir", str(scene_dir),
        "--template", str(template),
        "--base-id", scene_id,
        "--expected-count", "1",
        "--usdz-placeholder", "@usdz_root[gauss.usda]@",
        "--usdz-path-template", usdz_path_tpl,
        "--collision-placeholder", "@collision_root@",
        "--collision-path-template", collision_path_tpl,
    ]
    if overwrite:
        cmd.append("--overwrite")

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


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

    try:
        rc = build_scene_usda(
            scene_dir=args.scene_dir,
            repo_dir=args.repo_dir,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
