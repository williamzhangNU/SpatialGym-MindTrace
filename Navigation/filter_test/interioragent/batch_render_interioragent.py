#!/usr/bin/env python3
"""
Batch render indoor views for all 25 InteriorAgent scenes.

Output: visualization/interioragent/render/{scene_id}/indoor.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation
    python filter_test/interioragent/batch_render_interioragent.py [--skip-existing]
"""

import argparse
import subprocess
from pathlib import Path

NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InteriorAgent").resolve()
RENDER_ROOT = NAV_ROOT / "filter_test/visualization/interioragent/render"
RENDER_SCRIPT = NAV_ROOT / "filter_test/interioragent/render_interioragent_images.py"
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip scenes that already have indoor.png in render/",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(DATA_ROOT),
        help="InteriorAgent data root",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    scene_ids = sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and d.name.startswith("kujiale_")
    )

    print(f"[batch] Found {len(scene_ids)} scenes")
    print(f"[batch] Output: {RENDER_ROOT}")
    if not scene_ids:
        print("[batch] No scenes to render.")
        return

    RENDER_ROOT.mkdir(parents=True, exist_ok=True)

    for scene_id in scene_ids:
        indoor_png = RENDER_ROOT / scene_id / "indoor.png"
        if args.skip_existing and indoor_png.exists():
            print(f"[batch] Skip {scene_id} (exists)")
            continue

        print(f"[batch] Rendering {scene_id}...")
        cmd = [
            str(ISAAC_PYTHON),
            str(RENDER_SCRIPT),
            "--scene-id",
            scene_id,
            "--data-root",
            str(data_root),
            "--output-dir",
            str(RENDER_ROOT),
            "--headless",
        ]
        result = subprocess.run(cmd, cwd=str(NAV_ROOT))
        if result.returncode != 0:
            print(f"[batch] ERROR: {scene_id} failed (exit {result.returncode})")
        else:
            print(f"[batch] OK: {scene_id}")

    print("[batch] Done.")


if __name__ == "__main__":
    main()
