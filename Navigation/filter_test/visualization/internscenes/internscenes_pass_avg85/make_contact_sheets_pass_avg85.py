#!/usr/bin/env python3
"""
Build contact sheets for InternScenes: binary pass + avg_score_higher >= 8.5 only
(no minimum on individual dimensions). Same style as internscenes_pass_avg8: 5x5 grid,
top-view, corner_ne, and egocentric sheets. Outputs to this folder (internscenes_pass_avg85).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageOps

HIGHER_IS_BETTER_DIMS = [
    "structural_plausibility",
    "visual_clarity",
    "object_plausibility",
    "traversable_space",
]

SCRIPT_DIR = Path(__file__).resolve().parent
FILTER_TEST_DIR = SCRIPT_DIR.parent.parent
VLM_ROOT = FILTER_TEST_DIR / "vlm_scores" / "gemini"
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")

GRID_ROWS = 5
GRID_COLS = 5
SCENES_PER_SHEET = GRID_ROWS * GRID_COLS
TILE_SIZE = (320, 240)
PADDING = 12
BG_COLOR = (245, 245, 245)

parser = argparse.ArgumentParser(description="Contact sheets: pass + avg >= 8.5.")
parser.add_argument(
    "--output-dir",
    type=str,
    default=str(SCRIPT_DIR),
    help="Output directory (default: this script's folder).",
)
parser.add_argument(
    "--avg-threshold",
    type=float,
    default=8.5,
    help="Minimum avg_score_higher (default 8.5).",
)
parser.add_argument(
    "--max-scenes",
    type=int,
    default=0,
    help="Max scenes to show (0 = all matched).",
)
args = parser.parse_args()


def load_records() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not VLM_ROOT.exists():
        return records
    for room_dir in sorted(VLM_ROOT.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for path in sorted(room_dir.glob("*.json")):
            if path.stem.endswith("_binary"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "scores" not in data:
                continue
            data["_room_type"] = data.get("room_type") or room_type
            data["_score_json_path"] = str(path)
            records.append(data)
    return records


def is_match(record: Dict[str, Any], avg_threshold: float) -> bool:
    if not record.get("plausibility_pass"):
        return False
    if not record.get("color_pass"):
        return False
    avg = record.get("avg_score_higher")
    if avg is None or float(avg) < avg_threshold:
        return False
    return True


def build_scene_entry(record: Dict[str, Any]) -> Dict[str, Any]:
    room_type = str(record["_room_type"])
    scene_id = str(record["scene_id"])
    if "/" not in scene_id:
        scene_id = f"{room_type}/{scene_id}"
    _, scene_index = scene_id.split("/", 1)
    renders_dir = CONVERTED_ROOT / room_type / scene_index / "renders"
    top_path = renders_dir / "top.png"
    corner_path = renders_dir / "corner_ne.png"
    egocentric_path = renders_dir / "egocentric.png"
    if not top_path.exists():
        raise FileNotFoundError(f"Missing top render: {top_path}")
    if not corner_path.exists():
        raise FileNotFoundError(f"Missing corner render: {corner_path}")
    if not egocentric_path.exists():
        raise FileNotFoundError(f"Missing egocentric render: {egocentric_path}")

    scores = record.get("scores") or {}
    return {
        "scene_id": scene_id,
        "room_type": room_type,
        "usd_path": record.get("usd_path"),
        "avg_score_higher": record.get("avg_score_higher"),
        "scores": {dim: (scores.get(dim) or {}).get("score") for dim in HIGHER_IS_BETTER_DIMS},
        "score_json_path": record.get("_score_json_path"),
        "renders_dir": str(renders_dir),
        "top_path": str(top_path),
        "corner_path": str(corner_path),
        "egocentric_path": str(egocentric_path),
    }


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


def save_contact_sheets(
    selected_entries: List[Dict[str, Any]],
    out_dir: Path,
    key: str,
    prefix: str,
    num_sheets_per_view: int,
) -> List[str]:
    paths: List[str] = []
    for sheet_idx in range(num_sheets_per_view):
        start = sheet_idx * SCENES_PER_SHEET
        end = start + SCENES_PER_SHEET
        batch = selected_entries[start:end]
        canvas = make_canvas()
        for local_idx, entry in enumerate(batch):
            row = local_idx // GRID_COLS
            col = local_idx % GRID_COLS
            paste_tile(canvas, Path(entry[key]), row, col)
        out_path = out_dir / f"{prefix}_{sheet_idx + 1:02d}.png"
        canvas.save(out_path)
        paths.append(str(out_path))
    return paths


def main() -> None:
    if not VLM_ROOT.exists():
        raise FileNotFoundError(f"VLM scores root not found: {VLM_ROOT}")
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_records()
    matched_entries = [
        build_scene_entry(record)
        for record in records
        if is_match(record, avg_threshold=args.avg_threshold)
    ]
    matched_entries.sort(key=lambda e: (e.get("avg_score_higher") or 0), reverse=True)

    if args.max_scenes > 0:
        shown_entries = matched_entries[: args.max_scenes]
    else:
        shown_entries = matched_entries

    num_sheets_per_view = max(1, math.ceil(len(shown_entries) / SCENES_PER_SHEET))

    summary = {
        "selection_rule": f"binary pass (plaus+color) + avg_score_higher >= {args.avg_threshold}",
        "matched_scene_count": len(matched_entries),
        "shown_scene_count": len(shown_entries),
        "left_out_count": max(0, len(matched_entries) - len(shown_entries)),
        "view_used_for_corner_sheets": "corner_ne",
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "num_sheets_per_view": num_sheets_per_view,
        "note": "Each shown scene appears in top, corner, and egocentric sheets.",
    }

    top_sheet_paths = save_contact_sheets(
        shown_entries, out_dir, "top_path", "top_sheet", num_sheets_per_view
    )
    corner_sheet_paths = save_contact_sheets(
        shown_entries, out_dir, "corner_path", "corner_sheet", num_sheets_per_view
    )
    egocentric_sheet_paths = save_contact_sheets(
        shown_entries, out_dir, "egocentric_path", "egocentric_sheet", num_sheets_per_view
    )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "matched_scenes_all.json").write_text(
        json.dumps(matched_entries, indent=2), encoding="utf-8"
    )
    (out_dir / "matched_scenes_shown.json").write_text(
        json.dumps(shown_entries, indent=2), encoding="utf-8"
    )
    (out_dir / "contact_sheet_paths.json").write_text(
        json.dumps(
            {
                "top_sheets": top_sheet_paths,
                "corner_sheets": corner_sheet_paths,
                "egocentric_sheets": egocentric_sheet_paths,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[contact-sheet] Output dir: {out_dir}")
    print(f"[contact-sheet] Matched (pass + avg>={args.avg_threshold}): {len(matched_entries)}")
    print(f"[contact-sheet] Shown in sheets: {len(shown_entries)}")
    print(f"[contact-sheet] Top: {len(top_sheet_paths)}, Corner: {len(corner_sheet_paths)}, Egocentric: {len(egocentric_sheet_paths)}")


if __name__ == "__main__":
    main()
