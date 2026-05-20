"""Random connected-block shape USD generator (mental-rotation)."""

from __future__ import annotations

import argparse
import math
import random
import warnings
from itertools import permutations, product
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

from ..common import bind_material, create_material, create_stage, even_difficulties, write_manifest

DIRECTIONS: list[tuple[int, int, int]] = [
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
]
DIFFICULTY_BLOCKS: dict[int, int] = {1: 4, 2: 6, 3: 8}
SYMMETRY_REJECT_RETRIES: int = 200
# beta per difficulty: positive → far candidates (chain-like, easy rotation),
# negative → close candidates (compact, hard). See ``generate_positions``.
DIFFICULTY_COMPACTNESS_BIAS: dict[int, float] = {1: 1.8, 2: 0.0, 3: -1.8}

DEFAULT_COLOR: tuple[float, float, float] = (0.0, 0.78, 1.0)  # cyan
BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
EDGE_RATIO: float = 0.02
# CLEVR PBR presets (roughness, metallic) — mirror figural/primitives.py MATERIALS.
RUBBER: tuple[float, float] = (0.85, 0.00)
METAL: tuple[float, float] = (0.35, 1.00)
MATERIALS: dict[str, tuple[float, float]] = {"rubber": RUBBER, "metal": METAL}
DEFAULT_MATERIAL: tuple[float, float] = RUBBER

GridPos = tuple[int, int, int]
EdgeKey = tuple[int, GridPos]  # (axis, lower-end vertex)


# ---------------------------------------------------------------------------
# Cube rotation group — used to reject rotation-symmetric shapes
# ---------------------------------------------------------------------------

def _build_cube_rotations() -> list[tuple[tuple[int, int, int], ...]]:
    """Enumerate the 24 proper rotations of the cube (orientation-preserving)."""
    rots: list[tuple[tuple[int, int, int], ...]] = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for i, j in enumerate(perm):
                mat[i][j] = signs[i]
            det = (mat[0][0] * (mat[1][1]*mat[2][2] - mat[1][2]*mat[2][1])
                   - mat[0][1] * (mat[1][0]*mat[2][2] - mat[1][2]*mat[2][0])
                   + mat[0][2] * (mat[1][0]*mat[2][1] - mat[1][1]*mat[2][0]))
            if det == 1:
                rots.append(tuple(tuple(row) for row in mat))
    assert len(rots) == 24, f"expected 24 cube rotations, got {len(rots)}"
    return rots


_CUBE_ROTATIONS: list[tuple[tuple[int, int, int], ...]] = _build_cube_rotations()
_IDENTITY: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _canonical(positions: list[GridPos] | set[GridPos]) -> frozenset[GridPos]:
    """Translate so min on each axis is 0; return frozenset for set comparison."""
    mx = min(p[0] for p in positions)
    my = min(p[1] for p in positions)
    mz = min(p[2] for p in positions)
    return frozenset((p[0] - mx, p[1] - my, p[2] - mz) for p in positions)


def is_rotation_symmetric(positions: list[GridPos] | set[GridPos]) -> bool:
    """True if any non-identity proper cube rotation fixes the shape (orbit < 24)."""
    canon = _canonical(positions)
    for rot in _CUBE_ROTATIONS:
        if rot == _IDENTITY:
            continue
        rotated = [
            (rot[0][0]*p[0] + rot[0][1]*p[1] + rot[0][2]*p[2],
             rot[1][0]*p[0] + rot[1][1]*p[1] + rot[1][2]*p[2],
             rot[2][0]*p[0] + rot[2][1]*p[1] + rot[2][2]*p[2])
            for p in positions
        ]
        if _canonical(rotated) == canon:
            return True
    return False


# ---------------------------------------------------------------------------
# Block generation — frontier expansion
# ---------------------------------------------------------------------------

def _grow_one(rng: random.Random, n: int, beta: float) -> list[GridPos]:
    """Single attempt: grow ``n`` blocks from origin with compactness bias."""
    occupied: set[GridPos] = {(0, 0, 0)}
    while len(occupied) < n:
        cands_set: set[GridPos] = set()
        for cell in occupied:
            for dx, dy, dz in DIRECTIONS:
                nb = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                if nb not in occupied:
                    cands_set.add(nb)
        if not cands_set:
            break
        cands = list(cands_set)

        cx = sum(c[0] for c in occupied) / len(occupied)
        cy = sum(c[1] for c in occupied) / len(occupied)
        cz = sum(c[2] for c in occupied) / len(occupied)
        dists = [
            math.sqrt((c[0]-cx)**2 + (c[1]-cy)**2 + (c[2]-cz)**2)
            for c in cands
        ]
        dmax = max(dists) or 1.0
        weights = [math.exp(beta * d / dmax) for d in dists]
        occupied.add(rng.choices(cands, weights=weights, k=1)[0])

    return list(occupied)


def generate_positions(seed: int, difficulty: int) -> list[GridPos]:
    """Frontier expansion biased by distance-to-centroid; rejects rotation-symmetric shapes.

    Each step picks an empty neighbour weighted by ``exp(beta * d/dmax)`` with
    ``beta`` from ``DIFFICULTY_COMPACTNESS_BIAS``:

    * **d=1** (beta > 0): chain-like, landmark arms anchor orientation → easier.
    * **d=2** (beta = 0): uniform frontier expansion → baseline.
    * **d=3** (beta < 0): compact clusters, orientation cues collapse → harder.

    Rotation-symmetric samples (orbit < 24 under the cube rotation group) are
    rejected — they would give the task multiple equivalent goal poses. After
    ``SYMMETRY_REJECT_RETRIES`` retries, returns the last attempt with a
    ``RuntimeWarning``.

    Args:
        seed: RNG seed for reproducibility.
        difficulty: 1, 2, or 3 — selects block count and compactness bias.

    Returns:
        Connected list of integer grid positions, length ``DIFFICULTY_BLOCKS[difficulty]``.
    """
    rng = random.Random(seed)
    n = DIFFICULTY_BLOCKS.get(difficulty, 6)
    beta = DIFFICULTY_COMPACTNESS_BIAS.get(difficulty, 0.0)

    last: list[GridPos] = []
    for _ in range(SYMMETRY_REJECT_RETRIES):
        last = _grow_one(rng, n, beta)
        if not is_rotation_symmetric(last):
            return last
    warnings.warn(
        f"shape (seed={seed}, d={difficulty}) fell back to a rotation-symmetric "
        f"sample after {SYMMETRY_REJECT_RETRIES} retries",
        RuntimeWarning, stacklevel=2,
    )
    return last


# ---------------------------------------------------------------------------
# Silhouette (boundary) edge computation
# ---------------------------------------------------------------------------

def boundary_edges(positions: set[GridPos]) -> list[EdgeKey]:
    """Return the shape's exterior edges — one key per unique edge.

    An edge is shared by up to 4 cubes; it's interior (hidden) iff all 4 are
    present, otherwise on the silhouette.
    """
    edges: set[EdgeKey] = set()
    for x, y, z in positions:
        for axis in range(3):
            o1, o2 = (axis + 1) % 3, (axis + 2) % 3
            for a in (0, 1):
                for b in (0, 1):
                    v = [x, y, z]
                    v[o1] += a
                    v[o2] += b
                    edges.add((axis, (v[0], v[1], v[2])))

    def is_silhouette(axis: int, v: GridPos) -> bool:
        o1, o2 = (axis + 1) % 3, (axis + 2) % 3
        count = 0
        for d1 in (0, -1):
            for d2 in (0, -1):
                c = list(v)
                c[o1] += d1
                c[o2] += d2
                if (c[0], c[1], c[2]) in positions:
                    count += 1
        return count < 4

    return [e for e in edges if is_silhouette(*e)]


# ---------------------------------------------------------------------------
# USD geometry builders
# ---------------------------------------------------------------------------

# Outward-facing quad winding for an axis-aligned box with corners ordered as:
#   0:(-,-,-) 1:(+,-,-) 2:(+,+,-) 3:(-,+,-) 4:(-,-,+) 5:(+,-,+) 6:(+,+,+) 7:(-,+,+)
_BOX_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1), (4, 5, 6, 7),  # -z, +z
    (0, 1, 5, 4), (2, 3, 7, 6),  # -y, +y
    (0, 4, 7, 3), (1, 2, 6, 5),  # -x, +x
)


def _box_corners(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> list[Gf.Vec3f]:
    """Return 8 corners of an axis-aligned box."""
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    cx, cy, cz = center
    return [
        Gf.Vec3f(cx - hx, cy - hy, cz - hz), Gf.Vec3f(cx + hx, cy - hy, cz - hz),
        Gf.Vec3f(cx + hx, cy + hy, cz - hz), Gf.Vec3f(cx - hx, cy + hy, cz - hz),
        Gf.Vec3f(cx - hx, cy - hy, cz + hz), Gf.Vec3f(cx + hx, cy - hy, cz + hz),
        Gf.Vec3f(cx + hx, cy + hy, cz + hz), Gf.Vec3f(cx - hx, cy + hy, cz + hz),
    ]


def _build_edge_mesh(
    stage: Usd.Stage,
    path: str,
    edges: list[EdgeKey],
    positions: set[GridPos],
    cube_size: float,
    thickness: float,
    centroid: Gf.Vec3d,
    material: UsdShade.Material,
) -> UsdGeom.Mesh:
    """Merge silhouette edges into one flat-shaded ``UsdGeom.Mesh``.

    Each edge is a thin box (``thickness`` on off-axis dims, extended on its
    axis to close shared-corner gaps), shifted outward into empty quadrants so
    shared edges (2–3 cubes) aren't buried in cube material.
    """
    points: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []

    for axis, v in edges:
        o1, o2 = (axis + 1) % 3, (axis + 2) % 3
        size = [thickness, thickness, thickness]
        size[axis] = cube_size + thickness  # overlap neighbours → no corner gap
        center = [(v[i] - 0.5) * cube_size - centroid[i] for i in range(3)]
        center[axis] += cube_size / 2

        # Outward shift: classify the 4 surrounding cube quadrants in the o1/o2
        # plane, then push the box into empty space.
        occ: list[tuple[int, int]] = []
        for d1 in (0, -1):
            for d2 in (0, -1):
                c = list(v)
                c[o1] += d1
                c[o2] += d2
                if (c[0], c[1], c[2]) in positions:
                    occ.append((d1, d2))
        shift = thickness / 2
        if len(occ) == 1:                       # lone-cube edge → away from cube
            d1, d2 = occ[0]
            center[o1] -= (1 if d1 == 0 else -1) * shift
            center[o2] -= (1 if d2 == 0 else -1) * shift
        elif len(occ) == 3:                     # concave (3-cube) → into empty corner
            empty = next((d1, d2) for d1 in (0, -1) for d2 in (0, -1)
                         if (d1, d2) not in occ)
            d1, d2 = empty
            center[o1] += (1 if d1 == 0 else -1) * shift
            center[o2] += (1 if d2 == 0 else -1) * shift
        elif len(occ) == 2:                     # 2-cube shared: shift only if adjacent
            (d1a, d2a), (d1b, d2b) = occ
            if d1a == d1b:                      # both on same o1 side
                center[o1] -= (1 if d1a == 0 else -1) * shift
            elif d2a == d2b:                    # both on same o2 side
                center[o2] -= (1 if d2a == 0 else -1) * shift
            # else diagonal pair: no shift (rare; minor occlusion remains)

        base = len(points)
        points.extend(_box_corners((center[0], center[1], center[2]),
                                   (size[0], size[1], size[2])))
        counts.extend([4] * 6)
        for face in _BOX_FACES:
            indices.extend(base + i for i in face)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices))
    mesh.GetSubdivisionSchemeAttr().Set("none")  # sharp wireframe, no smoothing
    bind_material(mesh.GetPrim(), material)
    return mesh


# ---------------------------------------------------------------------------
# USD export
# ---------------------------------------------------------------------------

def export_usd(
    positions: list[GridPos],
    path: Path,
    cube_size: float = 0.4,
    color: tuple[float, float, float] = DEFAULT_COLOR,
    material: tuple[float, float] = DEFAULT_MATERIAL,
    edges: bool = True,
    target_half_extent: float = 0.8,
) -> None:
    """Export a connected-block shape to USD, bbox-centred and size-normalized.

    Origin is the **bounding-box centre** (not cube-centroid, which is
    shape-asymmetric for L/T shapes). ``cube_size`` is rescaled so the largest
    |axis| half-extent equals ``target_half_extent`` (SpatialGym ±0.8 m
    convention). ``material`` is a ``(roughness, metallic)`` PBR pair — see
    :data:`MATERIALS` for CLEVR presets.

    Args:
        positions: Integer grid positions of the connected cubes.
        path: Output ``.usd`` file path.
        cube_size: Initial cube side length in metres — rescaled internally.
        color: Cube RGB colour in 0-1.
        material: ``(roughness, metallic)`` PBR pair.
        edges: If True, add black wireframe edges (silhouette only).
        target_half_extent: Final bbox half-extent on the largest axis (metres).
    """
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))
    bbox_center = (
        (bbox_min[0] + bbox_max[0]) / 2.0,
        (bbox_min[1] + bbox_max[1]) / 2.0,
        (bbox_min[2] + bbox_max[2]) / 2.0,
    )
    # Solve cube_size so largest-axis half-extent = target_half_extent.
    # Half-extent = cube_size * (grid_half + 0.5 cube-face + EDGE_RATIO).
    raw_grid_half = max((bbox_max[i] - bbox_min[i]) / 2 + 0.5 for i in range(3))
    edge_pad = EDGE_RATIO if edges else 0.0
    cube_size = target_half_extent / (raw_grid_half + edge_pad)
    center = Gf.Vec3d(
        bbox_center[0] * cube_size,
        bbox_center[1] * cube_size,
        bbox_center[2] * cube_size,
    )

    stage, root = create_stage(path)
    roughness, metallic = material
    cube_mat = create_material(stage, "/Root/CubeMat", color, roughness=roughness, metallic=metallic)
    for i, (ix, iy, iz) in enumerate(positions):
        cube = UsdGeom.Cube.Define(stage, f"/Root/Cube_{i:02d}")
        cube.GetSizeAttr().Set(cube_size)
        cube.AddTranslateOp().Set(Gf.Vec3d(
            ix * cube_size - center[0],
            iy * cube_size - center[1],
            iz * cube_size - center[2],
        ))
        bind_material(cube.GetPrim(), cube_mat)

    if edges:
        edge_mat = create_material(stage, "/Root/EdgeMat", BLACK, roughness=0.90)
        thickness = max(cube_size * EDGE_RATIO, 0.005)
        positions_set = set(positions)
        _build_edge_mesh(
            stage, "/Root/Edges", boundary_edges(positions_set), positions_set,
            cube_size, thickness, center, edge_mat,
        )

    root.GetPrim().SetCustomDataByKey("num_cubes", len(positions))
    root.GetPrim().SetCustomDataByKey("cube_size", cube_size)
    root.GetPrim().SetCustomDataByKey("target_half_extent", target_half_extent)
    stage.Save()


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="Output directory for generated USDs.")
    parser.add_argument("-n", "--count", type=int, default=10,
                        help="Number of shapes (default: 10).")
    parser.add_argument("-d", "--difficulty", type=int, nargs="+", default=[1, 2, 3],
                        help="Difficulty levels — 1:4 blocks, 2:6, 3:8 (default: 1 2 3).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42).")
    parser.add_argument("--cube-size", type=float, default=0.4,
                        help="Side length of each cube in metres (default: 0.4).")
    parser.add_argument("--color", type=float, nargs=3, default=list(DEFAULT_COLOR),
                        metavar=("R", "G", "B"),
                        help="Cube RGB colour 0-1 (default: 0.0 0.78 1.0 = cyan).")
    parser.add_argument("--material", choices=list(MATERIALS), default="rubber",
                        help="CLEVR PBR preset (default: rubber).")
    parser.add_argument("--no-edges", action="store_true",
                        help="Omit black wireframe edges.")
    parser.add_argument("--manifest", action="store_true",
                        help="Write manifest.json to the output directory.")


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    material = MATERIALS[args.material]
    entries: list[dict] = []
    for i, difficulty in enumerate(even_difficulties(args.difficulty, args.count)):
        shape_seed = rng.randint(0, 2**31)
        positions = generate_positions(shape_seed, difficulty)
        filename = f"d{difficulty}_sample{i:04d}.usd"
        export_usd(
            positions, out / filename,
            cube_size=args.cube_size,
            color=tuple(args.color),  # type: ignore[arg-type]
            material=material,
            edges=not args.no_edges,
        )
        entries.append({
            "id": filename[:-4],
            "usd": filename,
            "difficulty": difficulty,
            "num_cubes": len(positions),
            "seed": shape_seed,
            "material": args.material,
        })
    if args.manifest:
        print(f"Manifest: {write_manifest(out, entries)}")
    print(f"Generated {len(entries)} shapes → {out}")
