"""
Download SAGE-3D InteriorGS USDZ files with Hugging Face CLI and place them into
their matching per-scene folders.

Example:
  python3 download_sage3d_interiorgs_usdz.py

This script scans scene folders like:
  /home/user/jingwen/Data/scene_assets/SAGE-3D/0001_839920

and downloads missing files like:
  839920.usdz

from dataset:
  spatialverse/SAGE-3D_InteriorGS_usdz

using hf download include patterns such as:
  InteriorGS_usdz/839920.usdz

Downloaded files are first placed under:
  <scenes_root>/InteriorGS_usdz/

and then moved into their matching scene folders.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

DATASET_ID = "spatialverse/SAGE-3D_InteriorGS_usdz"
DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D")
STAGING_SUBDIR = "InteriorGS_usdz"


def iter_scene_dirs(scenes_root: Path):
    for path in sorted(scenes_root.iterdir()):
        if not path.is_dir():
            continue
        if path.name == STAGING_SUBDIR or path.name.startswith("."):
            continue
        if "_" not in path.name:
            continue
        yield path


def build_scene_map(scenes_root: Path) -> dict[str, Path]:
    scene_map: dict[str, Path] = {}
    for scene_dir in iter_scene_dirs(scenes_root):
        scene_id = scene_dir.name.split("_", 1)[1]
        scene_map[scene_id] = scene_dir
    return scene_map


def chunked(items: list[str], chunk_size: int) -> list[list[str]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def build_hf_command(hf_bin: str, scenes_root: Path, scene_ids: list[str]) -> list[str]:
    cmd = [
        hf_bin,
        "download",
        DATASET_ID,
        "--repo-type",
        "dataset",
        "--local-dir",
        str(scenes_root),
    ]
    for scene_id in scene_ids:
        cmd.extend(["--include", f"{STAGING_SUBDIR}/{scene_id}.usdz"])
    return cmd


def run_one_hf_command(
    hf_bin: str,
    scenes_root: Path,
    scene_ids: list[str],
    disable_xet: bool,
    check: bool,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if disable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    cmd = build_hf_command(hf_bin=hf_bin, scenes_root=scenes_root, scene_ids=scene_ids)
    return subprocess.run(cmd, env=env, check=check)


def run_hf_download(
    scenes_root: Path,
    scene_ids: list[str],
    chunk_size: int,
    disable_xet: bool,
    fallback_to_single: bool,
) -> None:
    hf_bin = shutil.which("hf")
    if hf_bin is None:
        raise RuntimeError(
            "hf CLI not found. Install it first, for example:\n"
            "  curl -LsSf https://hf.co/cli/install.sh | bash"
        )

    if not scene_ids:
        print("[download-sage3d] No missing USDZ files to download.")
        return

    for idx, chunk in enumerate(chunked(scene_ids, chunk_size), start=1):
        print(
            f"[download-sage3d] Download chunk {idx}/{(len(scene_ids) + chunk_size - 1) // chunk_size} "
            f"({len(chunk)} files)"
        )
        result = run_one_hf_command(
            hf_bin=hf_bin,
            scenes_root=scenes_root,
            scene_ids=chunk,
            disable_xet=disable_xet,
            check=False,
        )
        if result.returncode == 0:
            continue
        if not fallback_to_single:
            raise subprocess.CalledProcessError(result.returncode, result.args)
        print(
            f"[download-sage3d] Chunk {idx} failed with exit code {result.returncode}. "
            "Falling back to one file at a time for this chunk."
        )
        for scene_id in chunk:
            single_result = run_one_hf_command(
                hf_bin=hf_bin,
                scenes_root=scenes_root,
                scene_ids=[scene_id],
                disable_xet=disable_xet,
                check=False,
            )
            if single_result.returncode != 0:
                print(
                    f"[download-sage3d] WARNING: failed to download {scene_id}.usdz "
                    f"(exit code {single_result.returncode})"
                )


def place_downloaded_files(
    scenes_root: Path,
    scene_map: dict[str, Path],
    overwrite: bool,
) -> tuple[int, int, list[str]]:
    staging_dir = scenes_root / STAGING_SUBDIR
    moved = 0
    skipped = 0
    missing = []

    for scene_id, scene_dir in sorted(scene_map.items()):
        src = staging_dir / f"{scene_id}.usdz"
        dst = scene_dir / f"{scene_id}.usdz"

        if not src.exists():
            if not dst.exists():
                missing.append(scene_id)
            continue

        if dst.exists():
            if overwrite:
                dst.unlink()
            else:
                skipped += 1
                continue

        shutil.move(str(src), str(dst))
        moved += 1

    return moved, skipped, missing


def cleanup_staging_dir(scenes_root: Path) -> None:
    staging_dir = scenes_root / STAGING_SUBDIR
    if not staging_dir.exists():
        return
    if any(staging_dir.iterdir()):
        return
    staging_dir.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download SAGE-3D InteriorGS USDZ files into matching scene folders."
    )
    parser.add_argument(
        "--scenes-root",
        type=Path,
        default=DEFAULT_SCENES_ROOT,
        help="SAGE-3D root containing scene folders like 0001_839920.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing USDZ files in scene folders.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=20,
        help="How many scene IDs to include in each hf download command.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on how many missing scene IDs to download. 0 means no limit.",
    )
    parser.add_argument(
        "--place-only",
        action="store_true",
        help="Skip hf download and only move already-downloaded files from staging into scene folders.",
    )
    parser.add_argument(
        "--disable-xet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set HF_HUB_DISABLE_XET=1 for hf download. Enabled by default for stability.",
    )
    parser.add_argument(
        "--fallback-to-single",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If a chunk download fails, retry files in that chunk one by one. Enabled by default.",
    )
    args = parser.parse_args()

    scenes_root = args.scenes_root.resolve()
    if not scenes_root.is_dir():
        print(f"ERROR: scenes root not found: {scenes_root}", file=sys.stderr)
        sys.exit(1)

    scene_map = build_scene_map(scenes_root)
    if not scene_map:
        print(f"ERROR: no scene folders found under {scenes_root}", file=sys.stderr)
        sys.exit(1)

    missing_scene_ids = [
        scene_id
        for scene_id, scene_dir in sorted(scene_map.items())
        if not (scene_dir / f"{scene_id}.usdz").exists()
    ]
    if args.limit > 0:
        missing_scene_ids = missing_scene_ids[: args.limit]

    print(f"[download-sage3d] Scene folders found: {len(scene_map)}")
    print(f"[download-sage3d] Missing USDZ before download: {len(missing_scene_ids)}")

    try:
        if not args.place_only:
            run_hf_download(
                scenes_root=scenes_root,
                scene_ids=missing_scene_ids,
                chunk_size=args.chunk_size,
                disable_xet=args.disable_xet,
                fallback_to_single=args.fallback_to_single,
            )
        moved, skipped, still_missing = place_downloaded_files(
            scenes_root=scenes_root,
            scene_map=scene_map,
            overwrite=args.overwrite,
        )
        cleanup_staging_dir(scenes_root)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[download-sage3d] Moved into scene folders: {moved}")
    print(f"[download-sage3d] Skipped existing in scene folders: {skipped}")
    print(f"[download-sage3d] Still missing after placement: {len(still_missing)}")
    if still_missing:
        print(f"[download-sage3d] Missing sample: {still_missing[:10]}")


if __name__ == "__main__":
    main()
