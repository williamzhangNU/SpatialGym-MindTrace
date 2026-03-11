#!/usr/bin/env python3
"""
Batch render Scenesmith scenes: top + corner for House and Room.

    cd /home/user/jingwen/SpatialGym/Navigation
    python filter_test/scenesmith/batch_render_scenesmith.py --headless
    python filter_test/scenesmith/batch_render_scenesmith.py --headless --skip-existing
    python filter_test/scenesmith/batch_render_scenesmith.py --headless --house-only
    python filter_test/scenesmith/batch_render_scenesmith.py --headless --room-only --max 10
"""

import argparse
import subprocess
import sys
from pathlib import Path

NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/scenesmith").resolve()
RENDER_SCRIPT = NAV_ROOT / "filter_test/scenesmith/render_scenesmith_images.py"
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")
OUTPUT_ROOT = NAV_ROOT / "filter_test/visualization/scenesmith/render"


def get_scene_ids(category: str, max_scenes: int | None) -> list[str]:
    """Return scene ids like house/scene_047 or room/scene_000."""
    cat_cap = "House" if category == "house" else "Room"
    cat_dir = DATA_ROOT / cat_cap
    if not cat_dir.is_dir():
        return []
    ids = []
    for d in sorted(cat_dir.iterdir()):
        if d.is_dir() and d.name.startswith("scene_"):
            usd = d / "mujoco" / "usd" / f"scene_{d.name}.usda"
            if usd.exists():
                ids.append(f"{category}/{d.name}")
                if max_scenes and len(ids) >= max_scenes:
                    break
    return ids


def run_render(scene_id: str, headless: bool, skip_existing: bool) -> bool:
    out_dir = OUTPUT_ROOT / scene_id.split("/", 1)[0]
    scene_name = scene_id.split("/", 1)[1]
    top_png = out_dir / f"{scene_name}_top.png"
    corner_png = out_dir / f"{scene_name}_corner.png"

    if skip_existing and top_png.exists() and corner_png.exists():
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
    ap.add_argument("--skip-existing", action="store_true", help="Skip scenes that already have both top and corner")
    ap.add_argument("--house-only", action="store_true")
    ap.add_argument("--room-only", action="store_true")
    ap.add_argument("--max", type=int, default=None, help="Max scenes per category (default: all)")
    args = ap.parse_args()

    categories = []
    if not args.room_only:
        categories.append("house")
    if not args.house_only:
        categories.append("room")

    all_ids = []
    for cat in categories:
        ids = get_scene_ids(cat, args.max)
        all_ids.extend(ids)
        print(f"[batch] {cat}: {len(ids)} scenes")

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
