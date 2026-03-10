#!/usr/bin/env python3
"""
Build combined corner-view contact sheets for InternScenes:

- First round: binary pass + avg_score_higher >= 8.5
  (from visualization/internscenes_pass_avg85/matched_scenes_shown.json)
- Second round: all scenes with binary pass AND avg_score_higher > 8.0
  (from internscenes/vlm_scores/gemini)

Images are taken from:
- Converted root (second round and any remaining first-round copies), OR
- SpatialGym_Nav/InternScenes-Gen (first-round final dataset), as fallback.

Output (in this folder by default):
- corner_sheet_01.png, corner_sheet_02.png, ...
- corner_coordinate_index.json  # maps (sheet,row,col) -> scene_id, room_type, corner_path
- corner_summary.json

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/internscenes_corner_pass8_combined
    python3 make_corner_sheets_combined.py

After that, you can tell me coordinates like:
    sheet 2, row 3, col 5
and I can map them back to exact scene_id via corner_coordinate_index.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageOps


SCRIPT_DIR = Path(__file__).resolve().parent

# First-round >=8.5 pass list (already built earlier)
PASS85_MATCHED_JSON = (
    SCRIPT_DIR.parent / "internscenes_pass_avg85" / "matched_scenes_shown.json"
)

# VLM scores (both rounds)
VLM_ROOT = (
    Path("/home/user/jingwen/SpatialGym/Navigation/filter_test/internscenes")
    / "vlm_scores"
    / "gemini"
)

# Render roots
CONVERTED_ROOT = Path(
    "/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
)
ROUND1_DATA_ROOT = Path(
    "/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InternScenes-Gen"
)


# Grid config: 10x10 like egocentric sheets you just used
GRID_ROWS = 10
GRID_COLS = 10
SCENES_PER_SHEET = GRID_ROWS * GRID_COLS
TILE_SIZE = (240, 180)
PADDING = 8
BG_COLOR = (245, 245, 245)


def load_first_round_ids() -> List[str]:
    """scene_ids from internscenes_pass_avg85/matched_scenes_shown.json."""
    if not PASS85_MATCHED_JSON.exists():
        return []
    raw = json.loads(PASS85_MATCHED_JSON.read_text(encoding="utf-8"))
    scene_ids: List[str] = []
    for entry in raw:
        sid = entry.get("scene_id")
        if not sid:
            continue
        room_type = entry.get("room_type")
        if room_type and "/" not in str(sid):
            sid = f"{room_type}/{sid}"
        scene_ids.append(str(sid))
    return scene_ids


def load_pass_gt8_ids() -> List[str]:
    """All scenes with binary pass + avg_score_higher > 8.0 from VLM scores."""
    ids: List[str] = []
    if not VLM_ROOT.exists():
        return ids
    for room_dir in sorted(VLM_ROOT.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for p in sorted(room_dir.glob("*.json")):
            if p.stem.endswith("_binary"):
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not (data.get("plausibility_pass") is True and data.get("color_pass") is True):
                continue
            avg = data.get("avg_score_higher")
            if avg is None:
                continue
            try:
                avg_f = float(avg)
            except Exception:
                continue
            if avg_f <= 8.0:
                continue
            scene_id = str(data.get("scene_id")) or p.stem
            if "/" not in scene_id:
                scene_id = f"{room_type}/{scene_id}"
            ids.append(scene_id)
    return ids


def resolve_render_paths(scene_id: str) -> Dict[str, Path] | None:
    """Return top/corner/egocentric paths from Converted or SpatialGym_Nav, or None if missing corner."""
    if "/" not in scene_id:
        return None
    room_type, scene_index = scene_id.split("/", 1)
    # Try Converted first
    base1 = CONVERTED_ROOT / room_type / scene_index / "renders"
    top1 = base1 / "top.png"
    corner1 = base1 / "corner_ne.png"
    ego1 = base1 / "egocentric.png"
    if corner1.is_file() and top1.is_file() and ego1.is_file():
        return {"top": top1, "corner": corner1, "egocentric": ego1}
    # Fallback: final dataset root (first-round dataset copy)
    base2 = ROUND1_DATA_ROOT / room_type / scene_index / "renders"
    top2 = base2 / "top.png"
    corner2 = base2 / "corner_ne.png"
    ego2 = base2 / "egocentric.png"
    if corner2.is_file() and top2.is_file() and ego2.is_file():
        return {"top": top2, "corner": corner2, "egocentric": ego2}
    return None


def make_canvas() -> Image.Image:
    width = PADDING + GRID_COLS * TILE_SIZE[0] + (GRID_COLS - 1) * PADDING + PADDING
    height = PADDING + GRID_ROWS * TILE_SIZE[1] + (GRID_ROWS - 1) * PADDING + PADDING
    return Image.new("RGB", (width, height), BG_COLOR)


def paste_tile(canvas: Image.Image, image_path: Path, row: int, col: int) -> None:
    with Image.open(image_path) as img:
        tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
    x = PADDING + col * (TILE_SIZE[0] + PADDING)
    y = PADDING + row * (TILE_SIZE[1] + PADDING)
    tile_x = x + (TILE_SIZE[0] - tile.width) // 2
    tile_y = y + (TILE_SIZE[1] - tile.height) // 2
    canvas.paste(tile, (tile_x, tile_y))


def build_index(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build coordinate index: (sheet,row,col) -> scene info."""
    index: Dict[str, Any] = {}
    for i, entry in enumerate(entries):
        sheet = (i // SCENES_PER_SHEET) + 1
        local = i % SCENES_PER_SHEET
        row = (local // GRID_COLS) + 1
        col = (local % GRID_COLS) + 1
        key = f"sheet{sheet}_row{row}_col{col}"
        index[key] = {
            "scene_id": entry["scene_id"],
            "room_type": entry["room_type"],
            "corner_path": entry["corner_path"],
            "sheet": sheet,
            "row": row,
            "col": col,
            "global_index": i + 1,
        }
    return index


def main() -> None:
    out_dir = SCRIPT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    first_round_ids = load_first_round_ids()
    pass_gt8_ids = load_pass_gt8_ids()

    first_set = set(first_round_ids)
    second_set = set(pass_gt8_ids)
    combined_ids = sorted(first_set | second_set)

    print(f"[combined] first_round_pass>=8.5: {len(first_set)}")
    print(f"[combined] pass>8.0 (all rounds): {len(second_set)}")
    print(f"[combined] union scene_ids: {len(combined_ids)}")

    # Build entries with resolved render paths, grouped by room_type for readability
    entries: List[Dict[str, Any]] = []
    missing: List[str] = []

    by_room: Dict[str, List[Dict[str, Any]]] = {"bedroom": [], "diningroom": [], "livingroom": []}

    for sid in combined_ids:
        if "/" not in sid:
            continue
        room_type, _ = sid.split("/", 1)
        paths = resolve_render_paths(sid)
        if paths is None:
            missing.append(sid)
            continue
        entry = {
            "scene_id": sid,
            "room_type": room_type,
            "top_path": str(paths["top"]),
            "corner_path": str(paths["corner"]),
            "egocentric_path": str(paths["egocentric"]),
        }
        if room_type in by_room:
            by_room[room_type].append(entry)
        else:
            entries.append(entry)

    # Ensure stable order: all bedrooms, then diningrooms, then livingrooms, then any others
    for rt in ["bedroom", "diningroom", "livingroom"]:
        entries.extend(sorted(by_room.get(rt, []), key=lambda e: e["scene_id"]))

    print(f"[combined] entries with corner path: {len(entries)}  (missing images for {len(missing)})")
    if missing:
        print("[combined] Missing corner_ne.png for:", ", ".join(sorted(missing)[:10]), "...")

    if not entries:
        print("[combined] No entries to show.")
        return

    num_sheets = max(1, math.ceil(len(entries) / SCENES_PER_SHEET))

    # Build sheets for three views: top, corner, egocentric.
    top_sheets: List[str] = []
    corner_sheets: List[str] = []
    egocentric_sheets: List[str] = []
    for sheet_idx in range(num_sheets):
        start = sheet_idx * SCENES_PER_SHEET
        batch = entries[start : start + SCENES_PER_SHEET]
        sheet_num = sheet_idx + 1

        # Top view
        canvas_top = make_canvas()
        for local_idx, entry in enumerate(batch):
            r = local_idx // GRID_COLS
            c = local_idx % GRID_COLS
            paste_tile(canvas_top, Path(entry["top_path"]), r, c)
        out_top = out_dir / f"top_sheet_{sheet_num:02d}.png"
        canvas_top.save(out_top)
        top_sheets.append(str(out_top))

        # Corner view
        canvas_corner = make_canvas()
        for local_idx, entry in enumerate(batch):
            r = local_idx // GRID_COLS
            c = local_idx % GRID_COLS
            paste_tile(canvas_corner, Path(entry["corner_path"]), r, c)
        out_corner = out_dir / f"corner_sheet_{sheet_num:02d}.png"
        canvas_corner.save(out_corner)
        corner_sheets.append(str(out_corner))

        # Egocentric view
        canvas_ego = make_canvas()
        for local_idx, entry in enumerate(batch):
            r = local_idx // GRID_COLS
            c = local_idx % GRID_COLS
            paste_tile(canvas_ego, Path(entry["egocentric_path"]), r, c)
        out_ego = out_dir / f"egocentric_sheet_{sheet_num:02d}.png"
        canvas_ego.save(out_ego)
        egocentric_sheets.append(str(out_ego))

        print(
            f"[combined] Saved sheet {sheet_num}: "
            f"{out_top.name}, {out_corner.name}, {out_ego.name}"
        )

    # Coordinate index for lookup from (sheet,row,col)
    index = build_index(entries)
    index_path = out_dir / "corner_coordinate_index.json"
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[combined] Saved index: {index_path}")

    summary = {
        "description": (
            "Combined corner sheets: first-round pass+avg>=8.5 UNION all rounds pass+avg>8.0. "
            "Images from Converted and SpatialGym_Nav/InternScenes-Gen."
        ),
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "scenes_per_sheet": SCENES_PER_SHEET,
        "num_sheets": num_sheets,
        "total_entries": len(entries),
        "first_round_ids": len(first_set),
        "pass_gt8_ids": len(second_set),
        "union_ids": len(combined_ids),
        "missing_corner_images": missing,
        "top_sheets": top_sheets,
        "corner_sheets": corner_sheets,
        "egocentric_sheets": egocentric_sheets,
        "coordinate_index_path": str(index_path),
        "coordinate_note": "Coordinates are 1-based: sheet 1..N, row 1..10, col 1..10. Use sheet/row/col to locate scenes.",
    }
    summary_path = out_dir / "corner_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[combined] Saved summary: {summary_path}")


if __name__ == "__main__":
    main()

