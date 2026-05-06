"""Shared primitive vocabulary and placement for figural generators.

Reused by CLEVR, spatial-relation, and any future figural generator that
composes coloured cubes/spheres/cylinders on a flat surface.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from typing import Callable

import trimesh
from pxr import Usd, UsdGeom

from ..common import bind_material, create_material, write_mesh

SHAPES: list[str] = ["cube", "cuboid", "sphere", "cylinder", "cone"]

COLORS: dict[str, tuple[float, float, float]] = {
    "red":    (0.85, 0.20, 0.20),
    "blue":   (0.20, 0.30, 0.90),
    "green":  (0.20, 0.80, 0.30),
    "yellow": (0.90, 0.85, 0.15),
    "purple": (0.60, 0.25, 0.85),
    "cyan":   (0.20, 0.85, 0.85),
    "orange": (0.95, 0.55, 0.15),
    "pink":   (0.95, 0.45, 0.65),
    "brown":  (0.55, 0.30, 0.12),
    "gray":   (0.50, 0.50, 0.52),
}

MATERIALS: dict[str, tuple[float, float]] = {  # (roughness, metallic)
    "metal":  (0.35, 1.00),
    "rubber": (0.85, 0.00),
}

# Color sub-pools for tasks that name objects to the agent — exclude lexical
# overlaps (cyan↔blue) a VLM may swap. Caller picks one set per scene.
NAMED_COLOR_POOLS: tuple[tuple[str, ...], ...] = (
    ("red", "blue", "green", "yellow", "purple", "orange"),
    ("red", "blue", "green", "cyan", "pink", "brown"),
)


def round_robin_sample(rng: random.Random, pool: Iterable[str], n: int) -> list[str]:
    """Sample ``n`` items so each pool entry appears as evenly as possible.

    Repeats a shuffled copy of ``pool`` then shuffles the result, so every entry
    appears ``floor(n / len(pool))`` or ``ceil(...)`` times in random order.
    Use this instead of ``rng.choice`` per item when the pool is small relative
    to ``n`` and you want to avoid all-collide scenes (e.g. all objects metal).
    """
    items = list(pool)
    rng.shuffle(items)
    out = [items[i % len(items)] for i in range(n)]
    rng.shuffle(out)
    return out


def xy_bounding_radius(shape: str, half_ext: float | tuple[float, float]) -> float:
    """XY circumscribed-circle radius for gap/overlap checks.

    Pass ``(hx, hy)`` for asymmetric cuboids; scalar for everything else.
    """
    if isinstance(half_ext, tuple):
        return math.hypot(*half_ext)
    if shape in ("cube", "cuboid"):
        return half_ext * math.sqrt(2)
    return half_ext


def make_primitive(
    shape: str,
    half_ext: float | tuple[float, float],
    half_h: float | None = None,
) -> trimesh.Trimesh:
    """Build a centred trimesh primitive.

    ``half_ext`` is the XY half-extent (radius for round shapes, half side-length for boxes).
    Pass ``(hx, hy)`` for asymmetric cuboids. ``half_h`` defaults to ``half_ext`` (or
    ``max(hx, hy)`` for tuple inputs).
    """
    if isinstance(half_ext, tuple):
        if shape != "cuboid":
            raise ValueError(f"Tuple half_ext only supported for cuboid, got {shape!r}")
        hx, hy = half_ext
        hh = max(hx, hy) if half_h is None else half_h
        return trimesh.creation.box(extents=[hx * 2, hy * 2, hh * 2])
    hh = half_ext if half_h is None else half_h
    if shape in ("cube", "cuboid"):
        return trimesh.creation.box(extents=[half_ext * 2, half_ext * 2, hh * 2])
    if shape == "sphere":
        return trimesh.creation.uv_sphere(radius=half_ext, count=[32, 32])
    if shape == "cylinder":
        return trimesh.creation.cylinder(radius=half_ext, height=hh * 2, sections=64)
    if shape == "cone":
        return trimesh.creation.cone(radius=half_ext, height=hh * 2, sections=64)
    raise ValueError(f"Unknown shape: {shape!r}")


def write_primitive(
    stage: Usd.Stage,
    prim_path: str,
    shape: str,
    color: tuple[float, float, float],
    roughness: float,
    metallic: float,
    half_ext: float | tuple[float, float],
    half_h: float | None = None,
    base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_z: float = 0.0,
) -> UsdGeom.Mesh:
    """Write a coloured primitive whose bottom rests at ``base_pos.z``.

    Shifts by the mesh's actual Z-min so cone (base at z=0, apex at z=h in trimesh)
    and Z-centred shapes (box/sphere/cylinder) both land flush on ``base_pos.z``.
    """
    mesh = make_primitive(shape, half_ext, half_h)
    cz_offset = -float(mesh.bounds[0][2])
    cx, cy, bz = base_pos
    usd_mesh = write_mesh(stage, prim_path, mesh, (cx, cy, bz + cz_offset), rot_z=rot_z)
    bind_material(
        usd_mesh.GetPrim(),
        create_material(stage, f"{prim_path}/Mat", color, roughness, metallic),
    )
    return usd_mesh


def place_objects(
    rng: random.Random,
    radii: list[float],
    *,
    bound: float,
    min_edge_gap: float = 0.0,
    retries: int = 100,
    extra_ok: Callable[[float, float, float], bool] | None = None,
) -> list[tuple[float, float]] | None:
    """Rejection-sample XY centres so every pair has ``min_edge_gap`` edge-to-edge clearance.

    Args:
        rng: Random generator.
        radii: Per-object XY bounding-circle radius used for gap and ``extra_ok`` checks.
            Pass ``xy_bounding_radius(shape, half_ext)`` to handle non-circular footprints.
        bound: Centres are drawn from ``[-bound, bound]^2``.
        min_edge_gap: Required edge-to-edge gap between any two placed objects.
        retries: Max sampling attempts per object.
        extra_ok: Optional per-candidate predicate ``f(x, y, r) -> bool`` for extra
            constraints (e.g. reserved-cell clearance).

    Returns:
        List of ``(x, y)`` centres (one per input radius), or ``None`` on failure.
    """
    placed: list[tuple[float, float, float]] = []
    for r in radii:
        for _ in range(retries):
            x, y = rng.uniform(-bound, bound), rng.uniform(-bound, bound)
            if (all(math.hypot(x-px, y-py) - r - pr >= min_edge_gap for px, py, pr in placed)
                    and (extra_ok is None or extra_ok(x, y, r))):
                placed.append((x, y, r))
                break
        else:
            return None
    return [(x, y) for x, y, _ in placed]
