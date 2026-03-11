#!/usr/bin/env python3
"""
Build collages for Scenesmith renders:
- House: first 25 scenes in 5x5 grid (top, corner)
- Room: first 30 scenes in 5x6 grid (top, corner)

Images from: filter_test/visualization/scenesmith/render/house/ and room/
Naming: scene_047_top.png, scene_047_corner.png

Output:
- scenesmith_house_5x5_top.png, scenesmith_house_5x5_corner.png
- scenesmith_room_5x6_top.png, scenesmith_room_5x6_corner.png

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test/visualization/scenesmith
    python make_scenesmith_collage.py
"""

from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
RENDER_ROOT = SCRIPT_DIR / "render"

HOUSE_GRID = (5, 5)  # 25 scenes
ROOM_GRID = (5, 6)  # 30 scenes
TILE_SIZE = (200, 150)
PADDING = 6
BG_COLOR = (245, 245, 245)


def collect_scenes(category: str, max_count: int) -> list[tuple[str, Path, Path]]:
    """
    Collect (scene_name, top_path, corner_path) for scenes that have both images.
    Returns sorted by scene name.
    """
    cat_dir = RENDER_ROOT / category
    if not cat_dir.is_dir():
        return []

    entries = []
    for p in sorted(cat_dir.iterdir()):
        if not p.is_file():
            continue
        if not p.name.endswith("_top.png"):
            continue
        scene_name = p.name.replace("_top.png", "")
        corner_path = cat_dir / f"{scene_name}_corner.png"
        if corner_path.exists():
            entries.append((scene_name, p, corner_path))
        if len(entries) >= max_count:
            break
    return entries


def make_collage(entries: list[tuple[str, Path, Path]], view_key: int, grid: tuple[int, int], out_name: str) -> None:
    """view_key: 0=top, 1=corner. grid: (rows, cols)."""
    rows, cols = grid
    w = PADDING + cols * TILE_SIZE[0] + (cols - 1) * PADDING + PADDING
    h = PADDING + rows * TILE_SIZE[1] + (rows - 1) * PADDING + PADDING

    canvas = Image.new("RGB", (w, h), BG_COLOR)
    for i, (_, top_path, corner_path) in enumerate(entries):
        path = top_path if view_key == 0 else corner_path
        row = i // cols
        col = i % cols
        with Image.open(path) as img:
            tile = ImageOps.contain(img.convert("RGB"), TILE_SIZE)
        x = PADDING + col * (TILE_SIZE[0] + PADDING)
        y = PADDING + row * (TILE_SIZE[1] + PADDING)
        tx = x + (TILE_SIZE[0] - tile.width) // 2
        ty = y + (TILE_SIZE[1] - tile.height) // 2
        canvas.paste(tile, (tx, ty))

    out_path = SCRIPT_DIR / out_name
    canvas.save(out_path, dpi=(150, 150))
    print(f"[scenesmith] Saved {out_path.name}")


def main() -> None:
    house_entries = collect_scenes("house", HOUSE_GRID[0] * HOUSE_GRID[1])
    room_entries = collect_scenes("room", ROOM_GRID[0] * ROOM_GRID[1])

    print(f"[scenesmith] House: {len(house_entries)} scenes, Room: {len(room_entries)} scenes")

    if len(house_entries) < 25:
        print(f"[scenesmith] WARNING: House has only {len(house_entries)} scenes with both top+corner (need 25)")
    if len(room_entries) < 30:
        print(f"[scenesmith] WARNING: Room has only {len(room_entries)} scenes with both top+corner (need 30)")

    if house_entries:
        make_collage(
            house_entries[:25],
            view_key=0,
            grid=HOUSE_GRID,
            out_name="scenesmith_house_5x5_top.png",
        )
        make_collage(
            house_entries[:25],
            view_key=1,
            grid=HOUSE_GRID,
            out_name="scenesmith_house_5x5_corner.png",
        )

    if room_entries:
        make_collage(
            room_entries[:30],
            view_key=0,
            grid=ROOM_GRID,
            out_name="scenesmith_room_5x6_top.png",
        )
        make_collage(
            room_entries[:30],
            view_key=1,
            grid=ROOM_GRID,
            out_name="scenesmith_room_5x6_corner.png",
        )

    print("[scenesmith] Done.")


if __name__ == "__main__":
    main()
