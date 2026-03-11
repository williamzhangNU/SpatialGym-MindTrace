#!/usr/bin/env python3
"""
Build 10x10 render collage for SAGE-3D.

Collects {scene_name}.jpg from render/01-10, ordered by category then scene.
Same layout as sage3d_occupancy_10x10 (100 scenes).

Output: sage3d_render_10x10.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/sage3d
    python make_sage3d_render_collage.py
"""

from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
RENDER_ROOT = SCRIPT_DIR / "render"
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/SAGE-3D")

GRID = (10, 10)  # 100 scenes
TILE_SIZE = (200, 150)  # rendered images 1024x768, use landscape tiles
PADDING = 6
BG_COLOR = (245, 245, 245)


def collect_render_paths() -> list[Path]:
    """Collect {scene_name}.jpg paths from render/01-10, sorted by category then scene."""
    paths = []
    for cat in sorted(DATA_ROOT.iterdir()):
        if not cat.is_dir() or not cat.name.isdigit():
            continue
        out_cat = RENDER_ROOT / cat.name
        if not out_cat.is_dir():
            continue
        for scene_dir in sorted(cat.iterdir()):
            if not scene_dir.is_dir() or "_" not in scene_dir.name:
                continue
            img_path = out_cat / f"{scene_dir.name}.jpg"
            if img_path.exists():
                paths.append(img_path)
            if len(paths) >= 100:
                return paths[:100]
    return paths[:100]


def main() -> None:
    paths = collect_render_paths()
    print(f"[sage3d] Found {len(paths)} render images")

    if len(paths) < 100:
        print(f"[sage3d] WARNING: only {len(paths)} scenes (need 100 for full grid)")

    rows, cols = GRID
    w = PADDING + cols * TILE_SIZE[0] + (cols - 1) * PADDING + PADDING
    h = PADDING + rows * TILE_SIZE[1] + (rows - 1) * PADDING + PADDING

    canvas = Image.new("RGB", (w, h), BG_COLOR)
    for i, path in enumerate(paths[:100]):
        row = i // cols
        col = i % cols
        with Image.open(path) as img:
            tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
        x = PADDING + col * (TILE_SIZE[0] + PADDING)
        y = PADDING + row * (TILE_SIZE[1] + PADDING)
        tx = x + (TILE_SIZE[0] - tile.width) // 2
        ty = y + (TILE_SIZE[1] - tile.height) // 2
        canvas.paste(tile, (tx, ty))

    out_path = SCRIPT_DIR / "sage3d_render_10x10.png"
    canvas.save(out_path, dpi=(150, 150))
    print(f"[sage3d] Saved {out_path.name}")


if __name__ == "__main__":
    main()
