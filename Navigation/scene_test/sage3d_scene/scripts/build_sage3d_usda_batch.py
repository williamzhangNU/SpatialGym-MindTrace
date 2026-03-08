"""
Batch-build SAGE-3D USDA scene files in-place.

For each scene directory under SAGE-3D root with name like "0001_839920", this script
expects:
  - <scene_id>.usdz
  - <scene_id>_collision.usd

It writes:
  - <scene_id>.usda

into the same scene directory by calling the official SAGE-3D builder through the
single-scene helper in build_sage3d_usda.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_sage3d_usda import REPO_DIR, build_scene_usda

SAGE3D_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D")


def iter_scene_dirs(scenes_root: Path):
    for path in sorted(scenes_root.iterdir()):
        if not path.is_dir():
            continue
        if path.name == "Collision_Mesh" or "_" not in path.name:
            continue
        yield path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-build USDA files for SAGE-3D scenes in-place."
    )
    parser.add_argument(
        "--scenes-root",
        type=Path,
        default=SAGE3D_ROOT,
        help="SAGE-3D root directory containing scene folders like 0001_839920.",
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
        help="Overwrite existing USDA files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on how many scene folders to process. 0 means no limit.",
    )
    args = parser.parse_args()

    scenes_root = args.scenes_root.resolve()
    repo_dir = args.repo_dir.resolve()
    if not scenes_root.is_dir():
        print(f"ERROR: scenes root not found: {scenes_root}", file=sys.stderr)
        sys.exit(1)

    processed = 0
    built = 0
    skipped = 0
    failed = 0

    for scene_dir in iter_scene_dirs(scenes_root):
        if args.limit > 0 and processed >= args.limit:
            break

        scene_id = scene_dir.name.split("_", 1)[1]
        usda_path = scene_dir / f"{scene_id}.usda"
        if usda_path.exists() and not args.overwrite:
            print(f"[SKIP] {usda_path} already exists")
            skipped += 1
            processed += 1
            continue

        try:
            print(f"[BUILD] {scene_dir}")
            rc = build_scene_usda(scene_dir=scene_dir, repo_dir=repo_dir, overwrite=args.overwrite)
            if rc != 0:
                failed += 1
                print(f"[FAIL] {scene_dir} returned exit code {rc}", file=sys.stderr)
            else:
                built += 1
                print(f"[OK] {scene_dir}")
        except FileNotFoundError as exc:
            skipped += 1
            print(f"[SKIP] {scene_dir}: {exc}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {scene_dir}: {exc}", file=sys.stderr)
        processed += 1

    print(
        f"[SUMMARY] Processed: {processed}, Built: {built}, Skipped: {skipped}, Failed: {failed}, "
        f"Scenes root: {scenes_root}"
    )
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
