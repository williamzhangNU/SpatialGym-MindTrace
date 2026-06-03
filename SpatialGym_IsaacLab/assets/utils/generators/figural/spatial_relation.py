"""Spatial relation scene pair generator (targets.usd + background.usd + manifest)."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pxr import Usd, UsdGeom

from ..common import create_stage, even_difficulties, with_retries, write_manifest
from .primitives import (
    COLORS, MATERIALS, NAMED_COLOR_POOLS, SHAPES,
    place_objects, round_robin_sample, write_primitive, xy_bounding_radius,
)

# ---------------------------------------------------------------------------
# Constants (must match spatial_relation/constants.py)
# ---------------------------------------------------------------------------

CELL_SIZE: float = 0.10
TABLE_HEIGHT: float = 0.004
N_MAX_TARGETS: int = 4

_BG_BOUND = 0.30           # centres drawn from [-_BG_BOUND, _BG_BOUND]^2
_BG_MIN_DIST = 0.02        # required edge-to-edge XY gap between background objects
_CELL_CLEARANCE = 0.015    # required gap from object edge to every reserved cell centre
_MAX_RETRIES = 200


# Only two sizes — guarantees an unambiguous larger/smaller comparison when a
# (shape, color) pair repeats.
SIZES: dict[str, tuple[float, float]] = {  # (half_extent, half_height)
    "small": (0.015, 0.025),
    "large": (0.035, 0.045),
}

# Cuboid uses distinct XY half-extents to be visually rectangular; heights match
# SIZES so it isn't disproportionately tall. "large" still strictly dominates
# "small" on all three axes (hx, hy, hh).
CUBOID_SIZES: dict[str, tuple[float, float, float]] = {  # (half_x, half_y, half_h)
    "small": (0.015, 0.025, 0.025),
    "large": (0.040, 0.055, 0.045),
}

# difficulty → (min_targets, max_targets, min_backgrounds, max_backgrounds)
DIFFICULTY_RANGES: dict[int, tuple[int, int, int, int]] = {
    1: (2, 2, 2, 2),
    2: (3, 3, 3, 3),
    3: (4, 4, 4, 5),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ObjectSpec:
    shape: str
    color: str
    size: str
    material: str

    @property
    def xy_radius(self) -> float:
        """XY circumscribed-circle radius — used for collision / cell-clearance checks."""
        if self.shape == "cuboid":
            hx, hy, _ = CUBOID_SIZES[self.size]
            return xy_bounding_radius(self.shape, (hx, hy))
        return xy_bounding_radius(self.shape, SIZES[self.size][0])


@dataclass
class PlacedObject:
    spec: ObjectSpec
    position: tuple[float, float]


# ---------------------------------------------------------------------------
# Uniqueness & naming
# ---------------------------------------------------------------------------

def _disambiguate(specs: list[ObjectSpec]) -> tuple[list[str], list[str]]:
    """Return per-spec ``(prim_name, description)``.

    When a ``(shape, color)`` pair repeats in ``specs``, ``prim_name`` gets a ``_size``
    suffix (USD prim uniqueness) and ``description`` gets a ``larger``/``smaller`` prefix
    (unambiguous because SIZES has exactly two entries).
    """
    dup = Counter((s.shape, s.color) for s in specs)
    names, descs = [], []
    for s in specs:
        if dup[(s.shape, s.color)] > 1:
            names.append(f"{s.color}_{s.shape}_{s.size}")
            adj = "larger" if s.size == "large" else "smaller"
            descs.append(f"{adj} {s.color} {s.shape}")
        else:
            names.append(f"{s.color}_{s.shape}")
            descs.append(f"{s.color} {s.shape}")
    return names, descs


# ---------------------------------------------------------------------------
# Scene sampling
# ---------------------------------------------------------------------------

def _sample_unique(rng: random.Random, n: int) -> list[ObjectSpec]:
    """Sample ``n`` specs from all (shape, color, size) triples — no two are fully identical.

    Picks one ``NAMED_COLOR_POOLS`` palette per scene (varying across scenes
    while keeping intra-scene colors unambiguous) and round-robin assigns
    materials from ``MATERIALS`` for finish variety.
    """
    color_pool = rng.choice(NAMED_COLOR_POOLS)
    triples = [(s, c, sz) for s in SHAPES for c in color_pool for sz in SIZES]
    rng.shuffle(triples)
    materials = round_robin_sample(rng, MATERIALS, n)
    return [
        ObjectSpec(shape=s, color=c, size=sz, material=m)
        for (s, c, sz), m in zip(triples[:n], materials)
    ]


def _place_background(
    rng: random.Random,
    objects: list[ObjectSpec],
    grid_size: int,
) -> list[PlacedObject] | None:
    """Sample XY positions s.t. every object's edge clears placed objects and grid-cell centres."""
    cell_centres = [
        ((-grid_size/2 + col + 0.5) * CELL_SIZE, (-grid_size/2 + row + 0.5) * CELL_SIZE)
        for col in range(grid_size) for row in range(grid_size)
    ]
    cell_ok = lambda x, y, r: all(
        math.hypot(x - cx, y - cy) - r >= _CELL_CLEARANCE for cx, cy in cell_centres
    )
    positions = place_objects(
        rng, [o.xy_radius for o in objects],
        bound=_BG_BOUND, min_edge_gap=_BG_MIN_DIST, retries=_MAX_RETRIES,
        extra_ok=cell_ok,
    )
    if positions is None:
        return None
    return [PlacedObject(spec=o, position=p) for o, p in zip(objects, positions)]


# ---------------------------------------------------------------------------
# USD helpers
# ---------------------------------------------------------------------------

def _write_spec(stage: Usd.Stage, prim_path: str, spec: ObjectSpec, base: tuple[float, float, float]) -> None:
    """Write ``spec`` at bottom-centre ``base`` (origin at bottom of the mesh)."""
    if spec.shape == "cuboid":
        hx, hy, half_h = CUBOID_SIZES[spec.size]
        half_ext: float | tuple[float, float] = (hx, hy)
    else:
        half_ext, half_h = SIZES[spec.size]
    roughness, metallic = MATERIALS[spec.material]
    write_primitive(
        stage, prim_path,
        shape=spec.shape, color=COLORS[spec.color],
        roughness=roughness, metallic=metallic,
        half_ext=half_ext, half_h=half_h, base_pos=base,
    )


def export_targets_usd(objects: list[ObjectSpec], path: Path) -> None:
    """Write targets.usd with N_MAX_TARGETS xform slots; active slots contain a mesh."""
    stage, _ = create_stage(path)
    for i in range(N_MAX_TARGETS):
        slot = f"/Root/target_{i}"
        UsdGeom.Xform.Define(stage, slot)
        if i < len(objects):
            _write_spec(stage, f"{slot}/Geom", objects[i], (0.0, 0.0, 0.0))
    stage.Save()


def export_background_usd(placed: list[PlacedObject], prim_names: list[str], path: Path) -> None:
    """Write background.usd with one mesh prim per object at its (x, y) position."""
    stage, _ = create_stage(path)
    for obj, name in zip(placed, prim_names):
        x, y = obj.position
        _write_spec(stage, f"/Root/{name}", obj.spec, (x, y, TABLE_HEIGHT))
    stage.Save()


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

def add_args(parser: argparse.ArgumentParser) -> None:
    _default = Path(__file__).resolve().parents[3] / "data" / "figural" / "spatial_relation"
    parser.add_argument("-o", "--output", type=Path, default=_default,
                        help=f"Output directory (default: {_default}).")
    parser.add_argument("-n", "--count", type=int, default=20,
                        help="Number of scenes (default: 20).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+",
                        choices=sorted(DIFFICULTY_RANGES), default=list(sorted(DIFFICULTY_RANGES)),
                        help=f"Difficulty levels (choices: {sorted(DIFFICULTY_RANGES)}).")
    parser.add_argument("--num-targets", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Override target count range.")
    parser.add_argument("--num-backgrounds", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Override background count range.")
    parser.add_argument("--grid-size", type=int, default=7,
                        help="Grid size for cell-clearance check (default: 7).")


@with_retries(100)
def _try_sample(
    rng: random.Random, args: argparse.Namespace, difficulty: int,
) -> tuple[int, list[ObjectSpec], list[PlacedObject]] | None:
    """One sample attempt; ``None`` when background placement fails (decorator retries)."""
    lo_t, hi_t, lo_b, hi_b = DIFFICULTY_RANGES[difficulty]
    nt = min(rng.randint(*(args.num_targets or (lo_t, hi_t))), N_MAX_TARGETS)
    nb = rng.randint(*(args.num_backgrounds or (lo_b, hi_b)))
    assert nt >= 1, f"nt must be >= 1, got {nt} (check --num-targets)"
    all_objs = _sample_unique(rng, nt + nb)
    placed_bg = _place_background(rng, all_objs[nt:], args.grid_size)
    if placed_bg is None:
        return None
    return nt, all_objs, placed_bg


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []

    for difficulty in even_difficulties(args.difficulty, args.count):
        nt, all_objs, placed_bg = _try_sample(rng, args, difficulty)

        scene_id = f"scene_{len(entries):04d}"
        scene_dir = out / scene_id

        # descriptions disambiguated across the whole scene; bg prim_names within background.usd only.
        _, descs = _disambiguate(all_objs)
        bg_prim_names, _ = _disambiguate([p.spec for p in placed_bg])

        scene_dir.mkdir(parents=True, exist_ok=True)
        export_targets_usd(all_objs[:nt], scene_dir / "targets.usd")
        export_background_usd(placed_bg, bg_prim_names, scene_dir / "background.usd")
        entries.append({
            "id": scene_id,
            "usd": {
                "target": f"{scene_id}/targets.usd",
                "background": f"{scene_id}/background.usd",
            },
            "target_objects": [
                {"prim_name": f"target_{i}", "description": d}
                for i, d in enumerate(descs[:nt])
            ],
            "background_objects": [
                {"prim_name": name, "description": d,
                 "position": [round(o.position[0], 4), round(o.position[1], 4)]}
                for o, name, d in zip(placed_bg, bg_prim_names, descs[nt:])
            ],
            "difficulty": difficulty,
        })

    print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} scenes → {out}")
