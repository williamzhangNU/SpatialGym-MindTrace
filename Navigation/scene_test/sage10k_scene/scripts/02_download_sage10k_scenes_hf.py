#!/usr/bin/env python3
"""
Extract unique SAGE-10k scene zip names from a HuggingFace listing text file,
then optionally download them via the HuggingFace CLI (`hf download`).

Default assumptions (can be overridden via CLI args):
- Source listing: /home/user/jingwen/Data/scene_assets/SAGE-10k/huggingface.txt
- Dataset repo: nvidia/SAGE-10k (repo-type: dataset)
- Download location: /home/user/jingwen/Data/scene_assets/SAGE-10k
  (the zips will appear under: <out-root>/scenes/<zip>)
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Iterable, List


ZIP_RE = re.compile(r"\b\d{8}_\d{6}_layout_[0-9a-f]{8}\.zip\b")


def extract_scene_zips(text: str) -> List[str]:
    # Preserve first-seen order while de-duplicating.
    seen = set()
    out: List[str] = []
    for m in ZIP_RE.finditer(text):
        name = m.group(0)
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def chunked(items: List[str], n: int) -> Iterable[List[str]]:
    if n <= 0:
        raise ValueError("chunk size must be positive")
    for i in range(0, len(items), n):
        yield items[i : i + n]


def unzip_scene_zip(zip_path: Path, delete_zip: bool) -> bool:
    scene_dir = zip_path.with_suffix("")
    try:
        scene_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(scene_dir)
        if delete_zip:
            zip_path.unlink()
        return True
    except Exception as e:
        print(f"[sage10k] ERROR: failed to unzip {zip_path.name}: {e}", file=sys.stderr)
        return False


def unzip_existing_zips(
    zip_names: List[str],
    scenes_dir: Path,
    skip_existing_dirs: bool,
    delete_zip: bool,
) -> int:
    unzipped = 0
    skipped = 0
    failed = 0

    for zip_name in zip_names:
        zip_path = scenes_dir / zip_name
        scene_dir = scenes_dir / zip_path.stem

        if not zip_path.exists():
            if scene_dir.exists():
                skipped += 1
            continue

        if skip_existing_dirs and scene_dir.exists():
            skipped += 1
            if delete_zip:
                zip_path.unlink(missing_ok=True)
            continue

        if unzip_scene_zip(zip_path, delete_zip=delete_zip):
            unzipped += 1
        else:
            failed += 1

    print(
        f"[sage10k] unzip summary: unzipped={unzipped} skipped_existing_dirs={skipped} failed={failed}"
    )
    return 0 if failed == 0 else 6


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-txt",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/SAGE-10k/huggingface.txt",
        help="Path to the saved HuggingFace listing text file.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="nvidia/SAGE-10k",
        help="HuggingFace dataset repo id.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/SAGE-10k",
        help="Local directory passed to `hf download --local-dir`. "
        "Downloaded zips will end up under <out-root>/scenes/.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract and write lists; do not download anything.",
    )
    parser.add_argument(
        "--unzip-only",
        action="store_true",
        help="Only unzip existing scene zip files under <out-root>/scenes; do not download.",
    )
    parser.add_argument(
        "--unzip-after-download",
        action="store_true",
        help="Unzip each scene zip after downloading.",
    )
    parser.add_argument(
        "--delete-zip-after-unzip",
        action="store_true",
        help="Delete each zip file after successful unzip.",
    )
    parser.add_argument(
        "--skip-existing-dirs",
        action="store_true",
        help="When unzipping, skip if the target folder already exists.",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="If >0, only process the first N extracted scenes.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index into the extracted scene list.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip downloads if the target zip already exists locally. "
        "(Recommended for resuming.)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="How many scene zips to include per `hf download` call. "
        "1 is safest; larger may be faster but depends on CLI behavior.",
    )
    args = parser.parse_args()

    source_path = Path(args.source_txt)
    if not source_path.exists():
        print(f"[sage10k] ERROR: source file not found: {source_path}", file=sys.stderr)
        return 2

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    scenes_dir = out_root / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    text = source_path.read_text(encoding="utf-8", errors="ignore")
    zips_all = extract_scene_zips(text)

    if not zips_all:
        print(
            "[sage10k] ERROR: no scene zip names matched. "
            "Expected pattern like 20251213_235331_layout_0466f62f.zip",
            file=sys.stderr,
        )
        return 3

    zips = zips_all[args.start :]
    if args.max_scenes and args.max_scenes > 0:
        zips = zips[: args.max_scenes]

    # Write de-duplicated list + URLs for convenient reuse.
    zips_list_path = out_root / "sage10k_scene_zips_unique.txt"
    urls_list_path = out_root / "sage10k_scene_urls.txt"

    urls = [
        f"https://huggingface.co/datasets/{args.repo_id}/resolve/main/scenes/{name}?download=true"
        for name in zips
    ]
    zips_list_path.write_text("\n".join(zips) + "\n", encoding="utf-8")
    urls_list_path.write_text("\n".join(urls) + "\n", encoding="utf-8")

    print(f"[sage10k] Extracted unique scene zips: {len(zips_all)} total")
    if args.start or args.max_scenes:
        print(f"[sage10k] Will process subset: {len(zips)} (start={args.start}, max={args.max_scenes})")
    print(f"[sage10k] Wrote zip list: {zips_list_path}")
    print(f"[sage10k] Wrote URL list: {urls_list_path}")

    if args.extract_only:
        print("[sage10k] extract-only done.")
        return 0

    if args.unzip_only:
        return unzip_existing_zips(
            zip_names=zips,
            scenes_dir=scenes_dir,
            skip_existing_dirs=args.skip_existing_dirs,
            delete_zip=args.delete_zip_after_unzip,
        )

    hf_path = shutil.which("hf")
    if not hf_path:
        print(
            "[sage10k] ERROR: `hf` CLI not found in PATH.\n"
            "Install it via `pip install -U huggingface_hub` and ensure `hf` is available, "
            "then run `hf auth login` if needed.",
            file=sys.stderr,
        )
        return 4

    # Download using hf CLI, keeping the repo folder structure under out_root.
    # We include exact zip paths under the dataset, e.g. "scenes/<zip>".
    total = len(zips)
    done = 0
    skipped = 0
    failed = 0

    for group in chunked(zips, args.batch):
        includes = [f"scenes/{name}" for name in group]

        if args.skip_existing:
            group_to_download = []
            for name in group:
                local_zip = scenes_dir / name
                if local_zip.exists():
                    skipped += 1
                else:
                    group_to_download.append(name)
            if not group_to_download:
                done += len(group)
                print(f"[sage10k] progress {done}/{total} (skipped existing: {skipped})")
                continue
            includes = [f"scenes/{name}" for name in group_to_download]

        # Like: hf download REPO --repo-type dataset --include "scenes/xxx.zip" --local-dir <out_root>
        # Files land at <out_root>/scenes/<zip> (no need to cd into scenes).
        cmd = [
            hf_path,
            "download",
            args.repo_id,
            "--repo-type",
            "dataset",
            "--local-dir",
            str(out_root),
        ]
        for inc in includes:
            cmd += ["--include", inc]

        try:
            subprocess.run(cmd, check=True)
            done += len(group)
            if args.unzip_after_download:
                for zip_name in group:
                    zip_path = scenes_dir / zip_name
                    scene_dir = scenes_dir / zip_path.stem
                    if args.skip_existing_dirs and scene_dir.exists():
                        if args.delete_zip_after_unzip and zip_path.exists():
                            zip_path.unlink(missing_ok=True)
                        continue
                    if zip_path.exists():
                        unzip_scene_zip(
                            zip_path,
                            delete_zip=args.delete_zip_after_unzip,
                        )
            print(f"[sage10k] progress {done}/{total} (skipped existing: {skipped})")
        except subprocess.CalledProcessError as e:
            failed += len(group)
            print(f"[sage10k] ERROR: download failed for group size={len(group)} (exit={e.returncode})", file=sys.stderr)
            # Continue to allow partial progress.

    print(f"[sage10k] Finished. processed={total} skipped_existing={skipped} failed={failed}")
    return 0 if failed == 0 else 5


if __name__ == "__main__":
    raise SystemExit(main())

