#!/usr/bin/env python3
"""
Remove extra NEWLY-ADDED scenes when a room type exceeds TARGET.
Only removes scenes that appear in added_scenes_*.json (newly added).
NEVER touches the original 100 (scenes not in any manifest).

Usage:
  python cleanup_extra_scenes.py --target 200
  (removes duplicate-added scenes so each type has at most 200)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")
ROOM_TYPES = ["bedroom", "diningroom", "livingroom"]

parser = argparse.ArgumentParser(description="Remove extra newly-added scenes per room type.")
parser.add_argument("--target", type=int, default=200, help="Max scenes to keep per type (default 200)")
parser.add_argument("--dry-run", action="store_true", help="List what would be removed, don't delete")
args = parser.parse_args()


def load_all_added_scene_ids() -> set[str]:
    """Merge scene IDs from all added_scenes_*.json manifests."""
    seen = set()
    for mf in sorted(SCRIPT_DIR.glob("added_scenes_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        data = json.loads(mf.read_text(encoding="utf-8"))
        seen.update(data.get("added_scene_ids", []))
    return seen


def main() -> None:
    added_ids = load_all_added_scene_ids()
    if not added_ids:
        print("No added_scenes_*.json found. Cannot distinguish original vs added - aborting for safety.")
        return

    for room_type in ROOM_TYPES:
        room_dir = CONVERTED_ROOT / room_type
        if not room_dir.is_dir():
            continue
        all_dirs = sorted([d for d in room_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
        if len(all_dirs) <= args.target:
            print(f"[{room_type}] {len(all_dirs)} scenes, OK (<= {args.target})")
            continue

        # Split: original (not in any manifest) vs added (in manifest)
        original = [d for d in all_dirs if f"{room_type}/{d.name}" not in added_ids]
        added = [d for d in all_dirs if f"{room_type}/{d.name}" in added_ids]
        # Only remove from the "added" pool; never touch original
        keep_from_added = max(0, args.target - len(original))
        to_remove = added[keep_from_added:]
        if not to_remove:
            print(f"[{room_type}] {len(all_dirs)} scenes, no added duplicates to remove")
            continue
        print(f"[{room_type}] {len(all_dirs)} scenes (original={len(original)}, added={len(added)}), removing {len(to_remove)} added duplicates")
        for d in to_remove:
            if args.dry_run:
                print(f"  would remove: {d.name}")
            else:
                shutil.rmtree(d)
                print(f"  removed: {d.name}")


if __name__ == "__main__":
    main()
