#!/usr/bin/env python3
"""
Extract one SceneSmith House tar archive into a same-name folder,
then delete the tar file after successful extraction.
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


DEFAULT_TAR_PATH = Path("/home/user/jingwen/Data/scene_assets/scenesmith/House/scene_047.tar").resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract one SceneSmith House .tar archive.")
    parser.add_argument(
        "--tar-path",
        type=str,
        default=str(DEFAULT_TAR_PATH),
        help="Path to the .tar archive, e.g. .../scene_047.tar",
    )
    args = parser.parse_args()

    tar_path = Path(args.tar_path).expanduser().resolve()
    if not tar_path.is_file():
        raise RuntimeError(f"Tar file not found: {tar_path}")
    if tar_path.suffix.lower() != ".tar":
        raise RuntimeError(f"Expected a .tar file, got: {tar_path}")

    output_dir = tar_path.with_suffix("")
    if output_dir.exists():
        if any(output_dir.iterdir()):
            raise RuntimeError(f"Output directory already exists and is not empty: {output_dir}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)

    print(f"[scenesmith-house] Extracting: {tar_path}")
    print(f"[scenesmith-house] Output dir: {output_dir}")

    try:
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(output_dir)
    except Exception:
        if output_dir.exists() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        raise

    tar_path.unlink()
    print(f"[scenesmith-house] Deleted tar: {tar_path}")
    print("[scenesmith-house] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
