#!/usr/bin/env python3
"""
Re-render egocentric (and top/corner_ne) for scenes that failed QC.

Reads scene IDs from rerender_egocentric_list.json, runs Isaac Sim render
for each scene (overwrites existing PNGs).

Usage:
  cd /home/user/jingwen/SpatialGym/Navigation/filter_test
  python visualization/egocentric_contact_sheets/rerender_egocentric.py

  # Dry run (list only, no delete/render):
  python visualization/egocentric_contact_sheets/rerender_egocentric.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
NAV_ROOT = Path("/home/user/jingwen/SpatialGym/Navigation").resolve()
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")
RENDER_SCRIPT = NAV_ROOT / "filter_test/internscenes/render_internscenes_gen_images.py"
ISAAC_PYTHON = Path("/home/user/isaacsim/python.sh")

LIST_JSON = SCRIPT_DIR / "rerender_egocentric_list.json"

parser = argparse.ArgumentParser(description="Re-render egocentric for QC-failed scenes.")
parser.add_argument("--dry-run", action="store_true", help="List scenes only, do not delete or render.")
args = parser.parse_args()


def main() -> None:
    data = json.loads(LIST_JSON.read_text(encoding="utf-8"))
    scene_ids = data["scenes_to_rerender"]
    print(f"[rerender] {len(scene_ids)} scenes to re-render")

    if args.dry_run:
        for sid in scene_ids:
            print(f"  {sid}")
        return

    for i, scene_id in enumerate(scene_ids):
        print(f"[rerender] [{i + 1}/{len(scene_ids)}] Rendering {scene_id}")

        cmd = [
            str(ISAAC_PYTHON),
            str(RENDER_SCRIPT),
            "--scene-id",
            scene_id,
            "--converted-root",
            str(CONVERTED_ROOT),
            "--headless",
        ]
        result = subprocess.run(cmd, cwd=str(NAV_ROOT / "filter_test"))
        if result.returncode != 0:
            print(f"[rerender] ERROR: {scene_id} failed (exit {result.returncode})")
            sys.exit(1)

    print("[rerender] Done. Re-run make_egocentric_10x10.py to regenerate contact sheets.")


if __name__ == "__main__":
    main()
