#!/usr/bin/env python3
"""
Append scenes with bad egocentric to rerender_egocentric_list.json.

Takes coordinates (1-based sheet row col), looks up scene via coordinate index,
and appends to scenes_to_rerender. Deduplicates.

Usage:
  python add_bad_egocentric.py 1 2 6  2 4 3  3 10 5
  python add_bad_egocentric.py --new-only 1 3 5  2 7 2
  (--new-only: use egocentric_coordinate_index_new.json from new-only contact sheets)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LIST_JSON = SCRIPT_DIR / "rerender_egocentric_list.json"


def get_index_json(new_only: bool, remainder: bool) -> Path:
    if new_only:
        p = SCRIPT_DIR / "egocentric_coordinate_index_new.json"
        if p.exists():
            return p
    if remainder:
        p = SCRIPT_DIR / "egocentric_coordinate_index_remainder.json"
        if p.exists():
            return p
    return SCRIPT_DIR / "egocentric_coordinate_index.json"


def lookup(sheet: int, row: int, col: int, index_json: Path) -> dict | None:
    if not index_json.exists():
        return None
    index = json.loads(index_json.read_text(encoding="utf-8"))
    key = f"sheet{sheet}_row{row}_col{col}"
    return index.get(key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add bad egocentric scenes to exclude list.")
    parser.add_argument("--new-only", action="store_true", help="Use index from new-only contact sheets")
    parser.add_argument("--remainder", action="store_true", help="Use index from remainder batch (201-250) contact sheets")
    parser.add_argument("coords", type=int, nargs="*", help="SHEET ROW COL [SHEET ROW COL ...]")
    args = parser.parse_args()

    if len(args.coords) % 3 != 0:
        print("Usage: add_bad_egocentric.py [--new-only] SHEET ROW COL [SHEET ROW COL ...]")
        sys.exit(1)
    coords = [(args.coords[i], args.coords[i + 1], args.coords[i + 2]) for i in range(0, len(args.coords), 3)]

    index_json = get_index_json(args.new_only, args.remainder)
    if not index_json.exists():
        print(f"Run make_egocentric_10x10.py first to create {index_json.name}")
        sys.exit(1)

    data = json.loads(LIST_JSON.read_text(encoding="utf-8")) if LIST_JSON.exists() else {"scenes_to_rerender": []}
    existing = set(data.get("scenes_to_rerender", []))
    added: list[str] = []

    for sheet, row, col in coords:
        scene = lookup(sheet, row, col, index_json)
        if not scene:
            print(f"[skip] No scene at sheet={sheet} row={row} col={col}")
            continue
        sid = f"{scene['room_type']}/{scene['scene_id']}"
        if sid not in existing:
            existing.add(sid)
            added.append(sid)
            print(f"[add] {sid} (sheet{sheet} row{row} col{col})")
        else:
            print(f"[skip] {sid} already in list")

    if added:
        data["scenes_to_rerender"] = sorted(existing)
        LIST_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Updated {LIST_JSON}: +{len(added)} scenes, total {len(data['scenes_to_rerender'])}")
    else:
        print("Nothing to add.")


if __name__ == "__main__":
    main()
