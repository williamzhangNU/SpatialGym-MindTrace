#!/usr/bin/env python3
"""
Clean and re-convert the SAGE-10k scenes that were left in a half-converted state.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()
CONVERT_SCRIPT = Path(
    "/home/user/jingwen/SpatialGym/Navigation/filter_test/sage-10k/convert_sage10k_scene.py"
).resolve()
SCENE_NAMES = [
    "20251213_131747_layout_c9a6b293",
    "20251213_155039_layout_1211c8c8",
    "20251214_014748_layout_b165aa1c",
    "20251214_065954_layout_e2e8383b",
    "20251214_101339_layout_274fcf8b",
    "20251214_105030_layout_4bddbe31",
    "20251214_111757_layout_d4bcbde2",
    "20251214_171806_layout_ff84c067",
]


def remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def main() -> int:
    if not CONVERT_SCRIPT.exists():
        raise RuntimeError(f"Convert script not found: {CONVERT_SCRIPT}")

    for scene_name in SCENE_NAMES:
        scene_dir = SCENES_ROOT / scene_name
        if not scene_dir.is_dir():
            raise RuntimeError(f"Scene dir not found: {scene_dir}")

        print(f"[rerun-sage10k] Cleaning scene: {scene_name}", flush=True)
        remove_path(scene_dir / "render")
        remove_path(scene_dir / "converted")
        remove_path(scene_dir / "scene_composed.usda")

        cmd = [
            sys.executable,
            str(CONVERT_SCRIPT),
            "--scene-dir",
            str(scene_dir),
        ]
        print(f"[rerun-sage10k] Re-converting scene: {scene_name}", flush=True)
        subprocess.run(cmd, check=True)

    print("[rerun-sage10k] Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
