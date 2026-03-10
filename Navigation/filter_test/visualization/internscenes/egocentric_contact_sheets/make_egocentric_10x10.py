#!/usr/bin/env python3
"""
Build 10x10 contact sheets of InternScenes egocentric renders.

Order: folder structure order (room_type sorted, scene_id sorted within each).
Output: one 10x10 sheet per room type, plus coordinate index for lookup.

Usage:
  python make_egocentric_10x10.py
  python make_egocentric_10x10.py --output-dir /path/to/output

To locate a scene from coordinates (e.g. sheet 1, row 3, col 5):
  python make_egocentric_10x10.py --lookup 1 3 5
  (1-based: sheet 1 = first sheet, row 3 = 4th row, col 5 = 6th column)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Tuple

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
CONVERTED_ROOT = Path(
    "/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
)

GRID_ROWS = 10
GRID_COLS = 10
SCENES_PER_SHEET = GRID_ROWS * GRID_COLS
TILE_SIZE = (240, 180)
PADDING = 8
BG_COLOR = (245, 245, 245)

parser = argparse.ArgumentParser(description="Make 10x10 egocentric contact sheets.")
parser.add_argument(
    "--output-dir",
    type=str,
    default=str(SCRIPT_DIR),
    help="Output directory for contact sheets and index.",
)
parser.add_argument(
    "--lookup",
    type=int,
    nargs=3,
    metavar=("SHEET", "ROW", "COL"),
    help="Lookup scene at 1-based coordinates: sheet row col",
)
parser.add_argument(
    "--new-only",
    action="store_true",
    help="Only include scenes from the latest added_scenes_*.json (for QC of newly added batch).",
)
parser.add_argument(
    "--max-per-type",
    type=int,
    default=0,
    help="Max scenes per room type (take first N by scene_id order). 0 = no limit. Use 200 to use only original+first-add.",
)
parser.add_argument(
    "--offset-per-type",
    type=int,
    default=0,
    help="Skip first N scenes per room type (use with --limit-per-type for remainder batch, e.g. offset=200 limit=50 for 201-250).",
)
parser.add_argument(
    "--limit-per-type",
    type=int,
    default=0,
    help="Take only N scenes per room type after offset (e.g. offset=200 limit=50 for scenes 201-250).",
)
parser.add_argument(
    "--remainder",
    action="store_true",
    help="For --lookup: use egocentric_coordinate_index_remainder.json from remainder batch sheets.",
)
args = parser.parse_args()


def collect_egocentric_entries(
    include_only: set[str] | None = None,
    max_per_type: int = 0,
    offset_per_type: int = 0,
    limit_per_type: int = 0,
) -> List[dict]:
    """
    Collect (room_type, scene_id, egocentric_path) in folder order.
    If include_only is set, only include scene_ids like "room_type/scene_id".
    If max_per_type > 0, take only first N per room type (by scene_id sort).
    If offset_per_type/limit_per_type, skip first offset then take limit (e.g. 200,50 for 201-250).
    """
    entries: List[dict] = []
    for room_dir in sorted(CONVERTED_ROOT.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        room_count = 0
        taken = 0
        for scene_id in sorted(room_dir.iterdir(), key=lambda p: p.name):
            if not scene_id.is_dir():
                continue
            egocentric_path = scene_id / "renders" / "egocentric.png"
            if not egocentric_path.exists():
                continue
            scene_key = f"{room_type}/{scene_id.name}"
            if include_only is not None and scene_key not in include_only:
                continue
            if max_per_type > 0 and room_count >= max_per_type:
                break
            if offset_per_type > 0 and room_count < offset_per_type:
                room_count += 1
                continue
            if limit_per_type > 0 and taken >= limit_per_type:
                break
            entries.append({
                "room_type": room_type,
                "scene_id": scene_id.name,
                "egocentric_path": str(egocentric_path),
            })
            room_count += 1
            taken += 1
    return entries


def make_canvas() -> Image.Image:
    width = PADDING + GRID_COLS * TILE_SIZE[0] + (GRID_COLS - 1) * PADDING + PADDING
    height = PADDING + GRID_ROWS * TILE_SIZE[1] + (GRID_ROWS - 1) * PADDING + PADDING
    return Image.new("RGB", (width, height), BG_COLOR)


def paste_tile(canvas: Image.Image, image_path: Path, row: int, col: int, entry: dict | None = None) -> bool:
    """Return True if pasted OK, False if image corrupted (gray placeholder used)."""
    try:
        with Image.open(image_path) as img:
            tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
    except OSError as e:
        if entry:
            print(f"[skip] Corrupted: {entry.get('room_type','')}/{entry.get('scene_id','')} - {e}")
        tile = Image.new("RGB", TILE_SIZE, (180, 180, 180))
    x = PADDING + col * (TILE_SIZE[0] + PADDING)
    y = PADDING + row * (TILE_SIZE[1] + PADDING)
    tile_x = x + (TILE_SIZE[0] - tile.width) // 2
    tile_y = y + (TILE_SIZE[1] - tile.height) // 2
    canvas.paste(tile, (tile_x, tile_y))
    return True


def build_index(entries: List[dict]) -> dict:
    """Build coordinate index: (sheet_1based, row_1based, col_1based) -> scene."""
    index = {}
    for i, entry in enumerate(entries):
        sheet = (i // SCENES_PER_SHEET) + 1
        local = i % SCENES_PER_SHEET
        row = (local // GRID_COLS) + 1
        col = (local % GRID_COLS) + 1
        key = f"sheet{sheet}_row{row}_col{col}"
        index[key] = {
            "room_type": entry["room_type"],
            "scene_id": entry["scene_id"],
            "egocentric_path": entry["egocentric_path"],
            "sheet": sheet,
            "row": row,
            "col": col,
            "global_index": i + 1,
        }
    return index


def main() -> None:
    out_dir = Path(args.output_dir).resolve()
    index_path = out_dir / "egocentric_coordinate_index.json"

    if args.lookup:
        sheet, row, col = args.lookup
        index_path = out_dir / "egocentric_coordinate_index.json"
        if args.new_only:
            pnew = out_dir / "egocentric_coordinate_index_new.json"
            if pnew.exists():
                index_path = pnew
        elif args.remainder:
            prema = out_dir / "egocentric_coordinate_index_remainder.json"
            if prema.exists():
                index_path = prema
        if not index_path.exists():
            print(f"Index not found: {index_path}. Run without --lookup first.")
            return
        index = json.loads(index_path.read_text(encoding="utf-8"))
        key = f"sheet{sheet}_row{row}_col{col}"
        scene = index.get(key)
        if scene:
            print(json.dumps(scene, indent=2))
        else:
            print(f"No scene at sheet={sheet} row={row} col={col}")
        return

    if not CONVERTED_ROOT.exists():
        raise FileNotFoundError(f"Converted root not found: {CONVERTED_ROOT}")

    include_only: set[str] | None = None
    if args.new_only:
        manifest_files = sorted(SCRIPT_DIR.glob("added_scenes_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not manifest_files:
            print("No added_scenes_*.json found. Run batch with --add-scenes-per-type first.")
            return
        # Merge from up to 3 most recent manifests (handles 3 parallel runs: bedroom, diningroom, livingroom)
        include_only = set()
        for mf in manifest_files[:3]:
            data = json.loads(mf.read_text(encoding="utf-8"))
            include_only.update(data.get("added_scene_ids", []))
        print(f"[new-only] Using {len(manifest_files[:3])} manifest(s): {len(include_only)} scenes")
    max_per_type = args.max_per_type if args.max_per_type > 0 else 0
    offset_per_type = args.offset_per_type if args.offset_per_type > 0 else 0
    limit_per_type = args.limit_per_type if args.limit_per_type > 0 else 0
    if max_per_type:
        print(f"[max-per-type] Limiting to first {max_per_type} per room type")
    if offset_per_type or limit_per_type:
        print(f"[offset/limit] offset={offset_per_type}, limit={limit_per_type} per type (scenes {offset_per_type+1}-{offset_per_type+limit_per_type})")
    entries = collect_egocentric_entries(
        include_only=include_only,
        max_per_type=max_per_type,
        offset_per_type=offset_per_type,
        limit_per_type=limit_per_type,
    )
    if not entries:
        print("No egocentric.png found.")
        return

    room_order = ["bedroom", "diningroom", "livingroom"]
    by_room: dict[str, list] = {r: [] for r in room_order}
    for e in entries:
        rt = e["room_type"]
        if rt in by_room:
            by_room[rt].append(e)
    reordered: List[dict] = []
    use_remainder = offset_per_type > 0 or limit_per_type > 0
    if use_remainder:
        # Remainder: sheet 1=bedroom, 2=diningroom, 3=livingroom (each ~50)
        for rt in room_order:
            reordered.extend(by_room.get(rt, []))
        if reordered != entries:
            entries = reordered
        print("[reorder] Remainder: sheet 1=bedroom, 2=diningroom, 3=livingroom")
    else:
        # Normal: interleave so sheet 1=bedroom 1-100, 2=diningroom 1-100, 3=livingroom 1-100, ...
        batch_size = 100
        batch_idx = 0
        while True:
            chunk = []
            for rt in room_order:
                L = by_room.get(rt, [])
                start = batch_idx * batch_size
                end = start + batch_size
                chunk.extend(L[start:end])
            if not chunk:
                break
            reordered.extend(chunk)
            batch_idx += 1
        if reordered != entries:
            entries = reordered
        print("[reorder] Sheets: 1=bedroom 1-100, 2=diningroom 1-100, 3=livingroom 1-100, 4=bedroom 101-200, ...")

    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = "egocentric_sheet_new_" if args.new_only else "egocentric_sheet_remainder_" if use_remainder else "egocentric_sheet_"
    if use_remainder and by_room:
        # One sheet per room type for remainder
        index = {}
        sheet_idx = 0
        for rt in room_order:
            room_entries = by_room.get(rt, [])
            if not room_entries:
                continue
            sheet_idx += 1
            canvas = make_canvas()
            for local_idx, entry in enumerate(room_entries):
                r, c = local_idx // GRID_COLS, local_idx % GRID_COLS
                paste_tile(canvas, Path(entry["egocentric_path"]), r, c, entry)
                row, col = local_idx // GRID_COLS + 1, local_idx % GRID_COLS + 1
                key = f"sheet{sheet_idx}_row{row}_col{col}"
                index[key] = {
                    "room_type": entry["room_type"],
                    "scene_id": entry["scene_id"],
                    "egocentric_path": entry["egocentric_path"],
                    "sheet": sheet_idx,
                    "row": row,
                    "col": col,
                    "global_index": len(index) + 1,
                }
            out_path = out_dir / f"{prefix}{sheet_idx:02d}_{rt}.png"
            canvas.save(out_path)
            print(f"Saved: {out_path} ({len(room_entries)} scenes)")
        num_sheets = sheet_idx
    else:
        index = build_index(entries)
        num_sheets = (len(entries) + SCENES_PER_SHEET - 1) // SCENES_PER_SHEET
        for sheet_idx in range(num_sheets):
            start = sheet_idx * SCENES_PER_SHEET
            batch = entries[start : start + SCENES_PER_SHEET]
            canvas = make_canvas()
            for local_idx, entry in enumerate(batch):
                r, c = local_idx // GRID_COLS, local_idx % GRID_COLS
                paste_tile(canvas, Path(entry["egocentric_path"]), r, c, entry)
            sheet_num = sheet_idx + 1
            room_type = batch[0]["room_type"] if batch else "unknown"
            out_path = out_dir / f"{prefix}{sheet_num:02d}_{room_type}.png"
            canvas.save(out_path)
            print(f"Saved: {out_path}")

    index_path = out_dir / (
        "egocentric_coordinate_index_new.json" if args.new_only
        else "egocentric_coordinate_index_remainder.json" if use_remainder
        else "egocentric_coordinate_index.json"
    )
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {index_path}")

    summary = {
        "total_scenes": len(entries),
        "num_sheets": num_sheets,
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "room_types": list({e["room_type"] for e in entries}),
        "coordinate_note": "User coordinates are 1-based: sheet 1, row 1-10, col 1-10. Use --lookup SHEET ROW COL to find scene.",
    }
    (out_dir / "egocentric_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Total: {len(entries)} scenes, {num_sheets} sheets")


if __name__ == "__main__":
    main()
