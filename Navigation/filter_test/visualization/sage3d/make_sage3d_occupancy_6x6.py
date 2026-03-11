#!/usr/bin/env python3
"""
Build 6x6 occupancy map collage for SAGE-3D.

Uses the same 36 scenes as sage3d_render_6x6.png (1-to-1 correspondence).
Output: sage3d_occupancy_6x6.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/sage3d
    python make_sage3d_occupancy_6x6.py
"""

from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/SAGE-3D")

# Same list as make_sage3d_render_6x6.py (first 36 for 6x6)
GOOD_SCENE_IDS = [
    "01/0023_840016",
    "01/0054_839895",
    "01/0066_839900",
    "01/0094_839965",
    "01/0099_839974",
    "01/0112_839996",
    "01/0633_840123",
    "02/0030_839913",
    "02/0085_839946",
    "02/0192_840120",
    "02/0432_839899",
    "03/0008_840170",
    "03/0157_840072",
    "03/0162_840082",
    "03/0169_840096",
    "03/0396_840157",
    "03/0410_840051",
    "03/0423_840010",
    "04/0196_840121",
    "05/0662_841479",
    "05/0694_841524",
    "05/0747_841602",
    "05/0879_841807",
    "06/0239_840874",
    "06/0272_840787",
    "06/0437_840213",
    "06/0475_840911",
    "09/0360_840321",
    "09/0607_841176",
    "09/0705_841541",
    "09/0818_841446",
    "09/0895_841146",
    "10/0257_840812",
    "10/0260_840805",
    "10/0321_840514",
    "10/0371_840235",
    "10/0760_840290",
]

GRID = (6, 6)
TILE_SIZE = (120, 120)  # occupancy maps are small, use square tiles
PADDING = 6
BG_COLOR = (240, 240, 240)


def collect_occupancy_paths() -> list[Path]:
    """Collect occupancy.png for the same 36 scenes as render 6x6."""
    paths = []
    for scene_id in GOOD_SCENE_IDS[: GRID[0] * GRID[1]]:
        occ_path = DATA_ROOT / scene_id / "occupancy.png"
        if occ_path.exists():
            paths.append(occ_path)
        else:
            print(f"[sage3d] Warning: missing {occ_path}")
    return paths


def main() -> None:
    paths = collect_occupancy_paths()
    print(f"[sage3d] Found {len(paths)} occupancy maps for 6x6")

    rows, cols = GRID
    n_cells = rows * cols
    if len(paths) < n_cells:
        print(f"[sage3d] WARNING: only {len(paths)} (need {n_cells})")

    w = PADDING + cols * TILE_SIZE[0] + (cols - 1) * PADDING + PADDING
    h = PADDING + rows * TILE_SIZE[1] + (rows - 1) * PADDING + PADDING

    canvas = Image.new("RGB", (w, h), BG_COLOR)
    for i, path in enumerate(paths[:n_cells]):
        row = i // cols
        col = i % cols
        with Image.open(path) as img:
            tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
        x = PADDING + col * (TILE_SIZE[0] + PADDING)
        y = PADDING + row * (TILE_SIZE[1] + PADDING)
        tx = x + (TILE_SIZE[0] - tile.width) // 2
        ty = y + (TILE_SIZE[1] - tile.height) // 2
        canvas.paste(tile, (tx, ty))

    out_path = SCRIPT_DIR / "sage3d_occupancy_6x6.png"
    canvas.save(out_path, dpi=(150, 150))
    print(f"[sage3d] Saved {out_path.name}")


if __name__ == "__main__":
    main()
