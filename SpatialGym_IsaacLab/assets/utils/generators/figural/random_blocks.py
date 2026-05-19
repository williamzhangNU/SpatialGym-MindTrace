"""Random connected-block shape USD generator (mental-rotation)."""

from __future__ import annotations

import argparse
import math
import random
from itertools import permutations, product
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

from ..common import bind_material, create_material, create_stage, even_difficulties, write_manifest

DIRECTIONS: list[tuple[int, int, int]] = [
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
]
DIFFICULTY_BLOCKS: dict[int, int] = {1: 4, 2: 6, 3: 8}
SYMMETRY_REJECT_RETRIES: int = 200  # cap on resampling attempts for asymmetric shapes
# Frontier-expansion bias by difficulty. Positive beta favours candidates far
# from the running centroid (chain shapes with landmark "arms" → easier
# rotation reasoning), negative beta favours close ones (compact / clustered
# shapes that collapse orientation cues → harder). Zero is uniform.
DIFFICULTY_COMPACTNESS_BIAS: dict[int, float] = {1: 1.8, 2: 0.0, 3: -1.8}

DEFAULT_COLOR: tuple[float, float, float] = (0.0, 0.78, 1.0)  # cyan
BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
EDGE_RATIO: float = 0.02
# CLEVR PBR presets (roughness, metallic) — mirror figural/primitives.py MATERIALS.
RUBBER: tuple[float, float] = (0.85, 0.00)
METAL: tuple[float, float] = (0.35, 1.00)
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

    Each step picks an empty cell adjacent to the current shape, weighted by
    ``softmax(beta * normalized_distance_to_centroid)`` where ``beta`` comes
    from ``DIFFICULTY_COMPACTNESS_BIAS``. Difficulty controls the bias:

    * **d=1** (beta > 0): chain-like; far candidates are preferred so the
      shape grows landmark arms that anchor orientation.
    * **d=2** (beta = 0): uniform; baseline frontier expansion.
    * **d=3** (beta < 0): compact / clustered; close candidates are preferred,
      collapsing orientation cues so rotation reasoning is genuinely harder.

    After each attempt the shape is checked against the 24-element cube
    rotation group; samples whose orbit collapses (any non-identity rotation
    fixes the shape) are resampled, since they would give the rotation task
    multiple equivalent goal poses. Falls back to the last attempt after
    ``SYMMETRY_REJECT_RETRIES`` retries.
    """
    rng = random.Random(seed)
    n = DIFFICULTY_BLOCKS.get(difficulty, 6)
    beta = DIFFICULTY_COMPACTNESS_BIAS.get(difficulty, 0.0)

    last: list[GridPos] = []
    for _ in range(SYMMETRY_REJECT_RETRIES):
        last = _grow_one(rng, n, beta)
        if not is_rotation_symmetric(last):
            return last
    return last  # exhausted retries — return the last attempt (still connected)


# ---------------------------------------------------------------------------
# Silhouette (boundary) edge computation
# ---------------------------------------------------------------------------

def boundary_edges(positions: set[GridPos]) -> list[EdgeKey]:
    """Return the shape's exterior edges — one key per unique edge.

    A grid edge is surrounded by up to 4 cubes sharing it. An edge is *interior*
    (hidden inside the shape) iff all 4 of those cubes are present; otherwise it
    lies on the silhouette and should be drawn.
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
    """Merge every silhouette edge into a single flat-shaded ``UsdGeom.Mesh`` prim.

    Each edge becomes a thin box extruded ``thickness`` on the 2 off-axis dims and
    slightly extended on the axis dim to close the tiny gap at shared corners.
    The box is shifted outward into the empty quadrant(s) so its full thickness
    is visible — without the shift, edges shared by 2/3 cubes get partially
    buried in cube material and look thinner than lone-cube edges.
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

    Translation puts the **bounding-box centre** at the origin (not the centroid
    of cube centres, which would be shape-asymmetric). ``cube_size`` is rescaled
    so the largest |axis| half-extent equals ``target_half_extent`` (default
    0.8 m, matching the SpatialGym ±0.8 asset convention).

    ``material`` is a ``(roughness, metallic)`` PBR pair — defaults to CLEVR
    rubber (``(0.85, 0.0)``); use :data:`METAL` for the CLEVR metal preset.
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
    # Largest half-extent in cube-size units. Cube faces extend ±0.5 from cube
    # centres; wireframe edges then shift outward by ``thickness = cube_size *
    # EDGE_RATIO`` from the outermost faces, so the final bbox half-extent in
    # the largest axis is ``cube_size * (raw_grid_half + edge_pad)``. Solve for
    # the cube_size that makes this exactly ``target_half_extent``.
    raw_grid_half = max(
        max(bbox_max[i] - bbox_center[i], bbox_center[i] - bbox_min[i]) + 0.5
        for i in range(3)
    )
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
    parser.add_argument("--material", choices=["rubber", "metal"], default="rubber",
                        help="CLEVR PBR preset (default: rubber).")
    parser.add_argument("--no-edges", action="store_true",
                        help="Omit black wireframe edges.")
    parser.add_argument("--manifest", action="store_true",
                        help="Write manifest.json to the output directory.")


def run(args: argparse.Namespace) -> None:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    material = METAL if args.material == "metal" else RUBBER
    entries: list[dict] = []
    for i, difficulty in enumerate(even_difficulties(args.difficulty, args.count)):
        shape_seed = rng.randint(0, 2**31)
        positions = generate_positions(shape_seed, difficulty)
        filename = f"d{difficulty}_sample{i:04d}.usd"
        export_usd(positions, out / filename, args.cube_size, tuple(args.color),  # type: ignore[arg-type]
                   material, not args.no_edges)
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
