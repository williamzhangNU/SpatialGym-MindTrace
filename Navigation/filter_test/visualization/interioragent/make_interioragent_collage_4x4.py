#!/usr/bin/env python3
"""
Build 4x4 collage for the 16 good InteriorAgent scenes.

Uses only the scenes with good USD Perspective (excludes 4, 8, 9, 21, 24, 25, 26, 30, 31).

Output:
    /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/interioragent/
    interioragent_collage_4x4.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/interioragent
    python make_interioragent_collage_4x4.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
RENDER_ROOT = SCRIPT_DIR / "render"

# 16 good scenes (use USD Perspective)
GOOD_SCENES = [
    "kujiale_0003", "kujiale_0020", "kujiale_0022", "kujiale_0032",
    "kujiale_0033", "kujiale_0034", "kujiale_0035", "kujiale_0036",
    "kujiale_0037", "kujiale_0038", "kujiale_0040", "kujiale_0042",
    "kujiale_0043", "kujiale_0065", "kujiale_0066", "kujiale_0067",
]

GRID_ROWS = 4
GRID_COLS = 4
TILE_SIZE = (320, 240)
PADDING = 8
BG_COLOR = (245, 245, 245)


def main() -> None:
    if not RENDER_ROOT.exists():
        print(f"[collage] Render root not found: {RENDER_ROOT}")
        print("[collage] Run batch_render_interioragent.py first.")
        return

    # Take first 16 from GOOD_SCENES (we have 15, pad with one more if needed)
    wanted = GOOD_SCENES[:16]
    entries: list[tuple[str, Path]] = []
    missing: list[str] = []

    for scene_id in wanted:
        indoor = RENDER_ROOT / scene_id / "indoor.png"
        if indoor.exists():
            entries.append((scene_id, indoor))
        else:
            missing.append(scene_id)

    print(f"[collage] Good scenes with indoor.png: {len(entries)}")
    if missing:
        print(f"[collage] Missing: {missing}")

    needed = GRID_ROWS * GRID_COLS
    if len(entries) < needed:
        print(f"[collage] WARNING: need {needed} for 4x4, got {len(entries)}")

    w = PADDING + GRID_COLS * TILE_SIZE[0] + (GRID_COLS - 1) * PADDING + PADDING
    h = PADDING + GRID_ROWS * TILE_SIZE[1] + (GRID_ROWS - 1) * PADDING + PADDING
    canvas = Image.new("RGB", (w, h), BG_COLOR)

    for i in range(needed):
        row = i // GRID_COLS
        col = i % GRID_COLS
        x = PADDING + col * (TILE_SIZE[0] + PADDING)
        y = PADDING + row * (TILE_SIZE[1] + PADDING)
        if i < len(entries):
            _, path = entries[i]
            with Image.open(path) as img:
                tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
        else:
            tile = Image.new("RGB", TILE_SIZE, BG_COLOR)
        tx = x + (TILE_SIZE[0] - tile.width) // 2
        ty = y + (TILE_SIZE[1] - tile.height) // 2
        canvas.paste(tile, (tx, ty))

    out_path = SCRIPT_DIR / "interioragent_collage_4x4.png"
    canvas.save(out_path, dpi=(150, 150))
    print(f"[collage] Saved {out_path.name}")


if __name__ == "__main__":
    main()
