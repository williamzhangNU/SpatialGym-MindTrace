#!/usr/bin/env python3
"""
Batch render SAGE-3D scenes: one view per scene (inside corner, 2m height, looking at center).

    cd /home/user/jingwen/SpatialGym/Navigation
    python3 filter_test/sage3d/batch_render_sage3d.py --headless
    python3 filter_test/sage3d/batch_render_sage3d.py --headless --skip-existing
    python3 filter_test/sage3d/batch_render_sage3d.py --headless --max 5
"""

import argparse
import subprocess
import sys
from pathlib import Path

NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/SAGE-3D").resolve()
RENDER_SCRIPT = NAV_ROOT / "filter_test/sage3d/render_sage3d_images.py"
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")
OUTPUT_ROOT = NAV_ROOT / "filter_test/visualization/sage3d/render"


def get_scene_ids(max_scenes: int | None) -> list[str]:
    """Return scene ids like 01/0023_840016, ordered by category then scene."""
    ids = []
    for cat in sorted(DATA_ROOT.iterdir()):
        if not cat.is_dir() or not cat.name.isdigit():
            continue
        for scene_dir in sorted(cat.iterdir()):
            if not scene_dir.is_dir() or "_" not in scene_dir.name:
                continue
            usd_id = scene_dir.name.split("_")[-1]
            usd_path = scene_dir / f"{usd_id}.usda"
            occ_path = scene_dir / "occupancy.json"
            if usd_path.exists() and occ_path.exists():
                ids.append(f"{cat.name}/{scene_dir.name}")
                if max_scenes and len(ids) >= max_scenes:
                    return ids
    return ids


def run_render(scene_id: str, headless: bool, skip_existing: bool) -> bool:
    cat, scene_name = scene_id.split("/", 1)
    out_dir = OUTPUT_ROOT / cat
    out_img = out_dir / f"{scene_name}.jpg"

    if skip_existing and out_img.exists():
        print(f"[batch] Skip {scene_id} (already rendered)")
        return True

    cmd = [
        str(ISAAC_PYTHON),
        str(RENDER_SCRIPT),
        "--scene-id",
        scene_id,
        "--headless" if headless else "",
    ]
    cmd = [c for c in cmd if c]

    print(f"[batch] Rendering {scene_id}")
    result = subprocess.run(cmd, cwd=str(NAV_ROOT))
    return result.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="Skip scenes that already have a render")
    ap.add_argument("--max", type=int, default=None, help="Max total scenes to render (default: all 100)")
    args = ap.parse_args()

    all_ids = get_scene_ids(args.max)
    print(f"[batch] SAGE-3D: {len(all_ids)} scenes to render")

    if not all_ids:
        print("[batch] No scenes to render")
        return

    failed = []
    for scene_id in all_ids:
        if not run_render(scene_id, args.headless, args.skip_existing):
            failed.append(scene_id)

    if failed:
        print(f"[batch] Failed: {failed}")
        sys.exit(1)
    print(f"[batch] Done. Rendered {len(all_ids)} scenes.")


if __name__ == "__main__":
    main()
