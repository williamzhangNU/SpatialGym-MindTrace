"""CLEVR multi-object USD scene generator (perspective-taking / mental-rotation)."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import trimesh

from .common import bind_material, create_material, create_stage, write_manifest, write_mesh

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

SHAPES: list[str] = ["cube", "sphere", "cylinder"]

SIZE_TO_RADIUS: dict[str, float] = {"small": 0.18, "large": 0.28}

COLORS: dict[str, tuple[float, float, float]] = {
    "red": (0.85, 0.20, 0.20),
    "blue": (0.20, 0.30, 0.90),
    "green": (0.20, 0.80, 0.30),
    "purple": (0.60, 0.25, 0.85),
    "cyan": (0.20, 0.85, 0.85),
    "yellow": (0.90, 0.85, 0.15),
    "orange": (0.95, 0.55, 0.15),
    "pink": (0.95, 0.45, 0.65),
}

MATERIALS: dict[str, tuple[float, float]] = {  # (roughness, metallic)
    "metal": (0.35, 1.0),
    "rubber": (0.85, 0.0),
}

DIFFICULTY_OBJECTS: dict[int, tuple[int, int]] = {1: (3, 4), 2: (5, 6), 3: (7, 8)}

_MIN_DIST = 0.20
_BOUND = 1.0
_RETRIES = 80


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class SceneObject:
    index: int
    shape: str
    size: str
    material: str
    color: str
    radius: float
    position: tuple[float, float, float]


# ---------------------------------------------------------------------------
# Mesh construction
# ---------------------------------------------------------------------------

def _make_mesh(shape: str, radius: float) -> trimesh.Trimesh:
    """Build a trimesh primitive for ``shape`` with given ``radius``."""
    if shape == "cube":
        return trimesh.creation.box(extents=[2.0 * radius] * 3)
    if shape == "sphere":
        return trimesh.creation.uv_sphere(radius=radius, count=[64, 64])
    if shape == "cylinder":
        return trimesh.creation.cylinder(radius=radius, height=2.0 * radius, sections=128)
    raise ValueError(f"Unknown shape: {shape}")


# ---------------------------------------------------------------------------
# Scene generation
# ---------------------------------------------------------------------------

def _place_objects(rng: random.Random, n: int) -> list[SceneObject] | None:
    objects: list[SceneObject] = []
    placed: list[tuple[float, float, float]] = []  # (x, y, radius)
    for i in range(n):
        size = rng.choice(list(SIZE_TO_RADIUS))
        r = SIZE_TO_RADIUS[size]
        shape, material, color = (rng.choice(SHAPES), rng.choice(list(MATERIALS)), rng.choice(list(COLORS)))
        for _ in range(_RETRIES):
            x, y = rng.uniform(-_BOUND, _BOUND), rng.uniform(-_BOUND, _BOUND)
            if all(math.dist((x, y), (px, py)) - r - pr >= _MIN_DIST for px, py, pr in placed):
                placed.append((x, y, r))
                objects.append(SceneObject(i, shape, size, material, color, r, (x, y, r)))
                break
        else:
            return None
    return objects


def generate_scene(seed: int, difficulty: int) -> list[SceneObject]:
    """Sample and place objects for one CLEVR scene."""
    rng = random.Random(seed)
    lo, hi = DIFFICULTY_OBJECTS.get(difficulty, (3, 8))
    for _ in range(100):
        result = _place_objects(rng, rng.randint(lo, hi))
        if result is not None:
            return result
    raise RuntimeError(f"Cannot place objects (seed={seed}, difficulty={difficulty})")


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def export_usd(objects: list[SceneObject], path: Path) -> None:
    """Export one CLEVR scene to a USD file.

    All shapes (cube / sphere / cylinder) are authored as ``UsdGeom.Mesh`` via
    trimesh so geometry, translation and material binding follow the same path.
    """
    stage, root = create_stage(path)
    for obj in objects:
        prim_path = f"/Root/obj_{obj.index}"
        roughness, metallic = MATERIALS[obj.material]
        mesh = write_mesh(stage, prim_path, _make_mesh(obj.shape, obj.radius), obj.position)
        material = create_material(stage, f"{prim_path}/Mat", COLORS[obj.color], roughness, metallic)
        bind_material(mesh.GetPrim(), material)
    root.GetPrim().SetCustomDataByKey("num_objects", len(objects))
    stage.Save()


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output directory for generated USDs.")
    parser.add_argument("-n", "--count", type=int, default=10,
                        help="Number of scenes (default: 10).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        help="Difficulty levels — 1:3-4 objects, 2:5-6, 3:7-8 (default: 1 2 3).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--manifest", action="store_true",
                        help="Write manifest.json to the output directory.")


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    entries: list[dict] = []
    for i in range(args.count):
        difficulty = rng.choice(args.difficulty)
        scene_seed = rng.randint(0, 2**31)
        objects = generate_scene(scene_seed, difficulty)
        filename = f"d{difficulty}_sample{i:04d}.usd"
        export_usd(objects, out / filename)
        entries.append({
            "id": filename[:-4],
            "usd": filename,
            "difficulty": difficulty,
            "num_objects": len(objects),
            "seed": scene_seed,
        })
    if args.manifest:
        print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} CLEVR scenes → {out}")
