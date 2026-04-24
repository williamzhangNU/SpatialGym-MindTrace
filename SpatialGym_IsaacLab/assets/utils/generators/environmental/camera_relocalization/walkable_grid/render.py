"""Walkable grid PNG visualization."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .grid import load_walkable_cells

_ROOM_PALETTE = [
    (100, 160, 220), (220, 120, 100), (100, 200, 140), (200, 170, 80),
    (170, 120, 200), (80, 190, 200), (220, 140, 180), (140, 180, 100),
    (200, 130, 60), (120, 140, 220),
]
_DOOR_COLOR = (255, 220, 0)
_NON_WALKABLE_COLOR = (80, 80, 80)


def render_walkable_png(scene_dir: Path) -> None:
    """Render ``walkable_grid.png`` for a scene from its ``walkable_cells.json``.

    Rooms are colored from a fixed palette, door-bridge cells (walkable cells
    spanning ≥ 2 rooms) are yellow, non-walkable cells inside rooms are grey.
    Writes ``walkable_grid.png`` into ``scene_dir``. No-op if
    ``walkable_cells.json`` is missing.
    """
    wj = scene_dir / "walkable_cells.json"
    if not wj.exists():
        return

    _, _, walkable, room_ids, _, _, _, room_cells = load_walkable_cells(wj)

    all_cells = room_cells | walkable
    if not all_cells:
        return

    xs = [c[0] for c in all_cells]
    ys = [c[1] for c in all_cells]
    ix_min, ix_max = min(xs), max(xs)
    iy_min, iy_max = min(ys), max(ys)

    scale = 10
    pad = 2
    w = (ix_max - ix_min + 1 + 2 * pad) * scale
    h = (iy_max - iy_min + 1 + 2 * pad) * scale
    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    door_cells = {
        (cx, cy) for cx, cy in walkable
        if len(room_ids.get((cx, cy), [])) >= 2
    }

    for cx, cy in all_cells:
        px = (cx - ix_min + pad) * scale
        py = (iy_max - cy + pad) * scale
        if (cx, cy) not in walkable:
            color = _NON_WALKABLE_COLOR
        elif (cx, cy) in door_cells:
            color = _DOOR_COLOR
        else:
            rid = room_ids.get((cx, cy), [0])[0]
            color = _ROOM_PALETTE[rid % len(_ROOM_PALETTE)]
        draw.rectangle([px + 1, py + 1, px + scale - 2, py + scale - 2], fill=color)

    all_rids: set[int] = set()
    for rids in room_ids.values():
        all_rids.update(rids)
    y0 = 5
    for rid in sorted(all_rids):
        c = _ROOM_PALETTE[rid % len(_ROOM_PALETTE)]
        draw.rectangle([5, y0, 15, y0 + 10], fill=c)
        draw.text((20, y0 - 2), f"Room {rid}", fill=(220, 220, 220))
        y0 += 14
    draw.rectangle([5, y0, 15, y0 + 10], fill=_DOOR_COLOR)
    draw.text((20, y0 - 2), "Door bridge", fill=(220, 220, 220))
    y0 += 14
    draw.rectangle([5, y0, 15, y0 + 10], fill=_NON_WALKABLE_COLOR)
    draw.text((20, y0 - 2), "Non-walkable", fill=(220, 220, 220))

    img.save(scene_dir / "walkable_grid.png")
