"""Spatial relation scene pair generator (targets.usd + background.usd + manifest)."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import trimesh
from pxr import UsdGeom

from .common import bind_material, create_material, create_stage, write_manifest, write_mesh

# ---------------------------------------------------------------------------
# Constants (must match spatial_relation/constants.py)
# ---------------------------------------------------------------------------

CELL_SIZE: float    = 0.10
TABLE_HEIGHT: float = 0.004
N_MAX_TARGETS: int  = 4

_BG_BOUND        = 0.30
_BG_MIN_DIST     = 0.08
_CELL_CLEARANCE  = 0.03
_MAX_RETRIES     = 200

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

SHAPES: list[str] = ["sphere", "cube", "cylinder"]

COLORS: dict[str, tuple[float, float, float]] = {
    "red":    (0.85, 0.18, 0.18),
    "blue":   (0.18, 0.28, 0.90),
    "green":  (0.18, 0.78, 0.28),
    "yellow": (0.90, 0.85, 0.12),
    "purple": (0.58, 0.22, 0.85),
    "cyan":   (0.18, 0.82, 0.82),
    "brown":  (0.55, 0.30, 0.12),
    "gray":   (0.50, 0.50, 0.52),
}

SIZES: dict[str, tuple[float, float]] = {  # (half_extent, half_height)
    "small":  (0.015, 0.025),
    "medium": (0.025, 0.035),
    "large":  (0.035, 0.045),
}

MATERIALS: dict[str, tuple[float, float]] = {  # (roughness, metallic)
    "metal":  (0.10, 0.00),
    "rubber": (0.85, 0.00),
}

# difficulty → (min_targets, max_targets, min_backgrounds, max_backgrounds)
DIFFICULTY_RANGES: dict[int, tuple[int, int, int, int]] = {
    1: (2, 2, 2, 3),
    2: (2, 3, 2, 4),
    3: (3, 4, 3, 4),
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
    def description(self) -> str:
        return f"{self.color} {self.shape}"

    @property
    def prim_name(self) -> str:
        return f"{self.color}_{self.shape}"


@dataclass
class PlacedObject:
    spec: ObjectSpec
    position: tuple[float, float]


# ---------------------------------------------------------------------------
# USD helpers
# ---------------------------------------------------------------------------

def _write_object(
    stage: object,
    prim_path: str,
    spec: ObjectSpec,
    base_pos: tuple[float, float, float],
) -> None:
    """Write one object mesh at prim_path; origin is at bottom-centre of object."""
    half_ext, half_h = SIZES[spec.size]
    roughness, metallic = MATERIALS[spec.material]
    cx, cy = base_pos[0], base_pos[1]
    side = half_ext * 2

    if spec.shape == "cube":
        tm = trimesh.creation.box(extents=[side, side, half_h * 2])
        cz = base_pos[2] + half_h
    elif spec.shape == "sphere":
        tm = trimesh.creation.uv_sphere(radius=half_ext, count=[32, 32])
        cz = base_pos[2] + half_ext
    else:  # cylinder
        tm = trimesh.creation.cylinder(radius=half_ext, height=half_h * 2, sections=64)
        cz = base_pos[2] + half_h

    write_mesh(stage, prim_path, tm, (cx, cy, cz))
    bind_material(
        stage.GetPrimAtPath(prim_path),  # type: ignore[attr-defined]
        create_material(stage, f"{prim_path}/Mat", COLORS[spec.color], roughness, metallic),
    )


# ---------------------------------------------------------------------------
# Scene sampling
# ---------------------------------------------------------------------------

def _sample_unique(rng: random.Random, n: int) -> list[ObjectSpec]:
    pool = [
        ObjectSpec(shape=s, color=c,
                   size=rng.choice(list(SIZES)), material=rng.choice(list(MATERIALS)))
        for s in SHAPES for c in COLORS
    ]
    rng.shuffle(pool)
    return pool[:n]


def _place_background(
    rng: random.Random,
    objects: list[ObjectSpec],
    grid_size: int,
) -> list[PlacedObject] | None:
    cell_centres = [
        ((-grid_size/2 + col + 0.5) * CELL_SIZE, (-grid_size/2 + row + 0.5) * CELL_SIZE)
        for col in range(grid_size) for row in range(grid_size)
    ]
    placed: list[tuple[float, float]] = []
    for obj in objects:
        for _ in range(_MAX_RETRIES):
            x, y = rng.uniform(-_BG_BOUND, _BG_BOUND), rng.uniform(-_BG_BOUND, _BG_BOUND)
            if (all(math.hypot(x-px, y-py) >= _BG_MIN_DIST for px, py in placed)
                    and all(math.hypot(x-cx, y-cy) >= _CELL_CLEARANCE for cx, cy in cell_centres)):
                placed.append((x, y))
                break
        else:
            return None
    return [PlacedObject(spec=obj, position=pos) for obj, pos in zip(objects, placed)]


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def export_targets_usd(objects: list[ObjectSpec], path: Path) -> None:
    """Write targets.usd with N_MAX_TARGETS xform slots; active slots contain a mesh."""
    stage, _ = create_stage(path)
    for i in range(N_MAX_TARGETS):
        slot = f"/Root/target_{i}"
        UsdGeom.Xform.Define(stage, slot)
        if i < len(objects):
            _write_object(stage, f"{slot}/Geom", objects[i], (0.0, 0.0, 0.0))
    stage.Save()


def export_background_usd(placed: list[PlacedObject], path: Path) -> None:
    """Write background.usd with one mesh prim per object at its (x, y) position."""
    stage, _ = create_stage(path)
    for obj in placed:
        x, y = obj.position
        _write_object(stage, f"/Root/{obj.spec.prim_name}", obj.spec, (x, y, TABLE_HEIGHT))
    stage.Save()


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

def add_args(parser: argparse.ArgumentParser) -> None:
    _default = Path(__file__).resolve().parents[2] / "data" / "spatial_relation"
    parser.add_argument("-o", "--output", type=Path, default=_default,
                        help=f"Output directory (default: {_default}).")
    parser.add_argument("-n", "--count", type=int, default=20,
                        help="Number of scenes (default: 20).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        help="Difficulty levels (default: 1 2 3).")
    parser.add_argument("--num-targets", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Override target count range.")
    parser.add_argument("--num-backgrounds", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Override background count range.")
    parser.add_argument("--grid-size", type=int, default=7,
                        help="Grid size for cell-clearance check (default: 7).")


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []
    attempts = 0

    while len(entries) < args.count and attempts < args.count * 10:
        attempts += 1
        difficulty = rng.choice(args.difficulty)
        lo_t, hi_t, lo_b, hi_b = DIFFICULTY_RANGES[difficulty]
        nt = min(rng.randint(*(args.num_targets      or (lo_t, hi_t))), N_MAX_TARGETS)
        nb =     rng.randint(*(args.num_backgrounds  or (lo_b, hi_b)))

        scene_id  = f"scene_{len(entries):04d}"
        scene_dir = out / scene_id
        all_objs  = _sample_unique(rng, max(1, nt) + nb)
        placed_bg = _place_background(rng, all_objs[nt:], args.grid_size)
        if placed_bg is None:
            continue

        scene_dir.mkdir(parents=True, exist_ok=True)
        export_targets_usd(all_objs[:nt],  scene_dir / "targets.usd")
        export_background_usd(placed_bg,   scene_dir / "background.usd")
        entries.append({
            "id": scene_id,
            "usd": {
                "target": f"{scene_id}/targets.usd",
                "background": f"{scene_id}/background.usd",
            },
            "target_objects": [
                {"prim_name": f"target_{i}", "description": s.description}
                for i, s in enumerate(all_objs[:nt])
            ],
            "background_objects": [
                {"prim_name": o.spec.prim_name, "description": o.spec.description,
                 "position": [round(o.position[0], 4), round(o.position[1], 4)]}
                for o in placed_bg
            ],
            "difficulty": difficulty,
        })

    if len(entries) < args.count:
        print(f"Warning: generated {len(entries)}/{args.count} scenes after {attempts} attempts.")
    print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} scenes → {out}")
