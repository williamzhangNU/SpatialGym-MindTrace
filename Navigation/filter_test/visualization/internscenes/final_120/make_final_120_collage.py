#!/usr/bin/env python3
"""
Build 10x12 collage for the final 120 InternScenes.

Reads scene_ids from internscenes_final_metadata.json scene_ids_final_keep.
Images from: /home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InternScenes-Gen/{room}/{idx}/renders/

Output (3 images in this folder):
- final_120_corner.png
- final_120_egocentric.png
- final_120_top.png

Corner: uses corner_sw.png if exists, else corner_ne.png.

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/internscenes/final_120
    python3 make_final_120_collage.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
FILTER_TEST = SCRIPT_DIR.parent.parent.parent  # final_120 -> internscenes -> visualization -> filter_test
META_PATH = FILTER_TEST / "scene_lists" / "internscenes" / "internscenes_final_metadata.json"
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InternScenes-Gen")

GRID_ROWS = 10
GRID_COLS = 12
TILE_SIZE = (200, 150)
PADDING = 6
BG_COLOR = (245, 245, 245)


def get_corner_path(renders_dir: Path) -> Path | None:
    """Prefer corner_sw, fallback to corner_ne."""
    for name in ("corner_sw.png", "corner_ne.png"):
        p = renders_dir / name
        if p.exists():
            return p
    return None


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    scene_ids = meta.get("scene_ids_final_keep", [])
    if len(scene_ids) != 120:
        print(f"[warn] Expected 120 scenes, got {len(scene_ids)}")

    entries: list[dict] = []
    missing: list[str] = []

    for sid in scene_ids:
        if "/" not in sid:
            continue
        room_type, scene_idx = sid.split("/", 1)
        renders = DATA_ROOT / room_type / scene_idx / "renders"
        corner = get_corner_path(renders)
        ego = renders / "egocentric.png"
        top = renders / "top.png"
        if corner and ego.exists() and top.exists():
            entries.append({
                "scene_id": sid,
                "corner": corner,
                "egocentric": ego,
                "top": top,
            })
        else:
            missing.append(sid)

    print(f"[final_120] Scenes with images: {len(entries)}, missing: {len(missing)}")
    if missing:
        print(f"[final_120] Missing: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    if len(entries) < 120:
        print(f"[final_120] WARNING: only {len(entries)} scenes have all 3 images")

    w = PADDING + GRID_COLS * TILE_SIZE[0] + (GRID_COLS - 1) * PADDING + PADDING
    h = PADDING + GRID_ROWS * TILE_SIZE[1] + (GRID_ROWS - 1) * PADDING + PADDING

    for view_name, key in [("corner", "corner"), ("egocentric", "egocentric"), ("top", "top")]:
        canvas = Image.new("RGB", (w, h), BG_COLOR)
        for i, ent in enumerate(entries[:120]):
            row = i // GRID_COLS
            col = i % GRID_COLS
            path = ent[key]
            with Image.open(path) as img:
                tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
            x = PADDING + col * (TILE_SIZE[0] + PADDING)
            y = PADDING + row * (TILE_SIZE[1] + PADDING)
            tx = x + (TILE_SIZE[0] - tile.width) // 2
            ty = y + (TILE_SIZE[1] - tile.height) // 2
            canvas.paste(tile, (tx, ty))

        out_path = SCRIPT_DIR / f"final_120_{view_name}.png"
        canvas.save(out_path, dpi=(150, 150))
        print(f"[final_120] Saved {out_path.name}")

    index = {
        "grid": f"{GRID_ROWS}x{GRID_COLS}",
        "total_scenes": len(entries),
        "scene_ids": [e["scene_id"] for e in entries[:120]],
        "missing": missing,
    }
    (SCRIPT_DIR / "final_120_index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[final_120] Saved final_120_index.json")


if __name__ == "__main__":
    main()
