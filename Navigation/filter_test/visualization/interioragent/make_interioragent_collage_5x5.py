#!/usr/bin/env python3
"""
Build 5x5 collage for all 25 InteriorAgent scenes.

Reads scene folders from InteriorAgent data root.
Each scene contributes one indoor.png to the grid.

Output:
    /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/interioragent/
    interioragent_collage_5x5.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/interioragent
    python make_interioragent_collage.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
RENDER_ROOT = SCRIPT_DIR / "render"  # render/{scene_id}/indoor.png

GRID_ROWS = 5
GRID_COLS = 5
TILE_SIZE = (280, 210)  # Slightly larger tiles for 25 scenes
PADDING = 8
BG_COLOR = (245, 245, 245)


def main() -> None:
    if not RENDER_ROOT.exists():
        print(f"[collage] Render root not found: {RENDER_ROOT}")
        print("[collage] Run batch_render_interioragent.py first.")
        return

    scene_dirs = sorted(
        d for d in RENDER_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("kujiale_")
    )

    entries: list[tuple[str, Path]] = []
    missing: list[str] = []

    for d in scene_dirs:
        indoor = d / "indoor.png"
        if indoor.exists():
            entries.append((d.name, indoor))
        else:
            missing.append(d.name)

    print(f"[collage] Scenes with indoor.png: {len(entries)}")
    if missing:
        print(f"[collage] Missing: {missing}")

    if len(entries) < 25:
        print(f"[collage] WARNING: expected 25 scenes, got {len(entries)}")

    # Sort by scene name for consistent order
    entries.sort(key=lambda x: x[0])

    w = PADDING + GRID_COLS * TILE_SIZE[0] + (GRID_COLS - 1) * PADDING + PADDING
    h = PADDING + GRID_ROWS * TILE_SIZE[1] + (GRID_ROWS - 1) * PADDING + PADDING

    canvas = Image.new("RGB", (w, h), BG_COLOR)

    for i, (scene_id, path) in enumerate(entries[:25]):
        row = i // GRID_COLS
        col = i % GRID_COLS
        with Image.open(path) as img:
            tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
        x = PADDING + col * (TILE_SIZE[0] + PADDING)
        y = PADDING + row * (TILE_SIZE[1] + PADDING)
        tx = x + (TILE_SIZE[0] - tile.width) // 2
        ty = y + (TILE_SIZE[1] - tile.height) // 2
        canvas.paste(tile, (tx, ty))

    out_path = SCRIPT_DIR / "interioragent_collage_5x5.png"
    canvas.save(out_path, dpi=(150, 150))
    print(f"[collage] Saved {out_path.name}")


if __name__ == "__main__":
    main()
