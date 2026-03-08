#!/usr/bin/env python3
"""
Remove from Converted all scenes that are not in the "kept" set (pass + avg >= 8.5).

Run this ONLY after:
  1) build_internscenes_ever_downloaded.py has been run (so we have the full tracking list).
  2) You have confirmed the list is correct and we can safely delete non-kept scenes.

Kept list is taken from internscenes_ever_downloaded.json (entries with kept=true).
Only scene directories under Converted are removed; Layout_info and vlm_scores are not touched.

Usage:
  cd /home/user/jingwen/SpatialGym/Navigation/filter_test
  python3 scene_lists/internscenes/cleanup_converted_non_kept.py --dry-run   # preview
  python3 scene_lists/internscenes/cleanup_converted_non_kept.py             # actually delete
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

FILTER_TEST = Path(__file__).resolve().parent.parent.parent
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")
EVER_DOWNLOADED_JSON = FILTER_TEST / "scene_lists" / "internscenes" / "internscenes_ever_downloaded.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove non-kept scenes from Converted.")
    parser.add_argument("--dry-run", action="store_true", help="Only list what would be removed.")
    args = parser.parse_args()

    if not EVER_DOWNLOADED_JSON.exists():
        raise FileNotFoundError(
            f"Run build_internscenes_ever_downloaded.py first: {EVER_DOWNLOADED_JSON}"
        )
    if not CONVERTED_ROOT.exists():
        raise FileNotFoundError(f"Converted not found: {CONVERTED_ROOT}")

    data = json.loads(EVER_DOWNLOADED_JSON.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    kept_ids = {e["scene_id"] for e in entries if e.get("kept")}
    to_remove = [e for e in entries if not e.get("kept")]

    removed_count = 0
    for e in to_remove:
        room_type = e["room_type"]
        scene_index = e["scene_index"]
        scene_dir = CONVERTED_ROOT / room_type / scene_index
        if not scene_dir.is_dir():
            continue
        if args.dry_run:
            print(f"  would remove: {scene_dir}")
        else:
            shutil.rmtree(scene_dir)
            print(f"  removed: {e['scene_id']}")
        removed_count += 1

    print(f"[cleanup] kept={len(kept_ids)} to_remove={len(to_remove)} actually_removed={removed_count}")
    if args.dry_run and removed_count > 0:
        print("[cleanup] Run without --dry-run to delete.")


if __name__ == "__main__":
    main()
