#!/usr/bin/env python3
"""
Merge all added_scenes_*.json into added_scenes_merged.json.

When you run 3 parallel batches (bedroom, diningroom, livingroom), each writes
a separate manifest. Run this after all 3 finish to merge them for --new-only.

Usage:
  python merge_added_manifests.py
"""

from __future__ import annotations

import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

def main() -> None:
    manifests = sorted(SCRIPT_DIR.glob("added_scenes_*.json"))
    # Exclude merged itself
    manifests = [p for p in manifests if "merged" not in p.name]
    if not manifests:
        print("No added_scenes_*.json found.")
        return

    all_ids: set[str] = set()
    for p in manifests:
        data = json.loads(p.read_text(encoding="utf-8"))
        ids = data.get("added_scene_ids", [])
        all_ids.update(ids)
        print(f"  {p.name}: {len(ids)} scenes")

    merged = sorted(all_ids)
    out_path = SCRIPT_DIR / "added_scenes_merged.json"
    out_path.write_text(
        json.dumps({
            "added_scene_ids": merged,
            "source_manifests": [p.name for p in manifests],
            "total_count": len(merged),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Merged: {len(merged)} scenes -> {out_path.name}")


if __name__ == "__main__":
    main()
