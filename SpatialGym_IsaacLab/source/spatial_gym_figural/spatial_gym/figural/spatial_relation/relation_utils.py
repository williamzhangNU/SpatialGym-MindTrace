"""Spatial relation constraint system — pure coordinate math, no Isaac Lab dependency."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch


# ---------------------------------------------------------------------------
# Relation descriptors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Directional:
    """Target is north/south/east/west of reference."""

    axis: int       # 0 = x (east/west), 1 = y (north/south)
    positive: bool  # True = north/east, False = south/west


@dataclass(frozen=True)
class Proximity:
    """Target within a distance along a single axis of reference.

    Threshold is stored in metres with a half-cell margin so that
    boundary cells are included despite float rounding.
    """

    axis: int         # 0 = horizontal (east-west), 1 = vertical (north-south)
    threshold: float  # metres (includes half-cell margin)


@dataclass(frozen=True)
class Comparative:
    """Target closer to ref_indices[0] than ref_indices[1]."""


@dataclass(frozen=True)
class Ordinal:
    """Target is the extreme object along an axis."""

    axis: int
    is_max: bool


@dataclass(frozen=True)
class Betweenness:
    """Target between two references along an axis."""

    axis: int


Relation = Directional | Proximity | Comparative | Ordinal | Betweenness


# ---------------------------------------------------------------------------
# Constraint
# ---------------------------------------------------------------------------

@dataclass
class Constraint:
    """A spatial relation constraint with typed relation."""

    relation: Relation
    target_idx: int
    ref_indices: list[int] = field(default_factory=list)
    description: str = ""


# ---------------------------------------------------------------------------
# Difficulty gating
# ---------------------------------------------------------------------------

DIFFICULTY_TYPES: dict[int, list[type]] = {
    1: [Directional, Proximity],
    2: [Directional, Proximity, Comparative, Ordinal],
    3: [Directional, Proximity, Comparative, Ordinal, Betweenness],
}

# Cardinal directions: name -> (axis, positive)
DIRECTIONS: dict[str, tuple[int, bool]] = {
    "north": (1, True), "south": (1, False),
    "east": (0, True), "west": (0, False),
}

_SUPERLATIVES = {
    "north": "northernmost", "south": "southernmost",
    "east": "easternmost", "west": "westernmost",
}

_AXIS_DIR_LABELS: dict[int, tuple[str, str]] = {
    0: ("east", "west"),
    1: ("north", "south"),
}

_MIN_GAP = 0.02  # minimum coordinate difference to count as a relation


# ---------------------------------------------------------------------------
# Constraint checking
# ---------------------------------------------------------------------------

def check_constraint(c: Constraint, positions: torch.Tensor) -> bool:
    """Check whether *c* is satisfied given object positions ``(N, 3)``."""
    t = positions[c.target_idx, :2]
    rel = c.relation

    if isinstance(rel, Directional):
        diff = (t[rel.axis] - positions[c.ref_indices[0], rel.axis]).item()
        return diff > 0 if rel.positive else diff < 0

    if isinstance(rel, Proximity):
        diff = abs(t[rel.axis].item() - positions[c.ref_indices[0], rel.axis].item())
        return diff <= rel.threshold

    if isinstance(rel, Comparative):
        a, b = positions[c.ref_indices[0], :2], positions[c.ref_indices[1], :2]
        return torch.norm(t - a).item() < torch.norm(t - b).item()

    if isinstance(rel, Ordinal):
        val = t[rel.axis].item()
        col = positions[:, rel.axis]
        return val >= col.max().item() - 1e-4 if rel.is_max else val <= col.min().item() + 1e-4

    if isinstance(rel, Betweenness):
        a = positions[c.ref_indices[0], rel.axis].item()
        b = positions[c.ref_indices[1], rel.axis].item()
        return min(a, b) < t[rel.axis].item() < max(a, b)

    return False


# ---------------------------------------------------------------------------
# Candidate builders
# ---------------------------------------------------------------------------

def _make_directional(
    tidx: int, ridx: int, positions: torch.Tensor,
    t_desc: str, r_desc: str,
) -> list[Constraint]:
    """Generate directional constraints for each axis where gap exceeds threshold."""
    diff = positions[tidx, :2] - positions[ridx, :2]
    results: list[Constraint] = []
    for name, (ax, positive) in DIRECTIONS.items():
        d = diff[ax].item()
        # positive direction => d > 0; negative => d < 0
        if d * (1 if positive else -1) > _MIN_GAP:
            results.append(Constraint(
                Directional(ax, positive), tidx, [ridx],
                f"{t_desc} is {name} of {r_desc}",
            ))
    return results


def _make_proximity(
    tidx: int, ridx: int, positions: torch.Tensor,
    t_desc: str, r_desc: str, cell_size: float,
    max_threshold_cells: int = 3,
) -> list[Constraint]:
    """Generate per-axis proximity constraints if objects are close enough."""
    diff = torch.abs(positions[tidx, :2] - positions[ridx, :2])
    results: list[Constraint] = []
    for ax in (0, 1):
        threshold_cells = math.ceil(diff[ax].item() / cell_size)
        if threshold_cells < 1 or threshold_cells > max_threshold_cells:
            continue
        # +0.5 cell margin so the boundary sits between cells, tolerating bg offset.
        threshold_m = (threshold_cells + 0.5) * cell_size
        axis_name = _AXIS_DIR_LABELS[ax][0] + "-" + _AXIS_DIR_LABELS[ax][1]
        results.append(Constraint(
            Proximity(ax, threshold_m), tidx, [ridx],
            f"{t_desc} is within {threshold_cells} cells of {r_desc}"
            f" along the {axis_name} axis",
        ))
    return results


def _make_comparative(
    tidx: int, a_idx: int, b_idx: int, positions: torch.Tensor,
    t_desc: str, a_desc: str, b_desc: str,
) -> list[Constraint]:
    t_xy = positions[tidx, :2]
    da = torch.norm(t_xy - positions[a_idx, :2]).item()
    db = torch.norm(t_xy - positions[b_idx, :2]).item()
    if abs(da - db) < _MIN_GAP:
        return []
    closer, farther = (a_idx, b_idx) if da < db else (b_idx, a_idx)
    descs = {a_idx: a_desc, b_idx: b_desc}
    return [Constraint(
        Comparative(), tidx, [closer, farther],
        f"{t_desc} is closer to {descs[closer]} than to {descs[farther]}",
    )]


def _make_ordinal(
    tidx: int, positions: torch.Tensor, t_desc: str,
) -> list[Constraint]:
    """Generate ordinal constraints if target is the extreme object along an axis."""
    results: list[Constraint] = []
    for name, (ax, is_max) in DIRECTIONS.items():
        val = positions[tidx, ax].item()
        col = positions[:, ax]
        extreme = col.max().item() if is_max else col.min().item()
        if abs(val - extreme) < 1e-4:
            results.append(Constraint(
                Ordinal(ax, is_max), tidx, [],
                f"{t_desc} is the {_SUPERLATIVES[name]} object",
            ))
    return results


def _make_betweenness(
    tidx: int, b_idx: int, c_idx: int, positions: torch.Tensor,
    t_desc: str, b_desc: str, c_desc: str,
) -> list[Constraint]:
    results: list[Constraint] = []
    for ax in (0, 1):
        lo = min(positions[b_idx, ax].item(), positions[c_idx, ax].item())
        hi = max(positions[b_idx, ax].item(), positions[c_idx, ax].item())
        if lo + _MIN_GAP < positions[tidx, ax].item() < hi - _MIN_GAP:
            pos_dir, neg_dir = _AXIS_DIR_LABELS[ax]
            results.append(Constraint(
                Betweenness(ax), tidx, [b_idx, c_idx],
                f"{t_desc} is between {b_desc} and {c_desc} "
                f"along the {pos_dir}-{neg_dir} direction",
            ))
    return results


# ---------------------------------------------------------------------------
# Public API: extract constraints from a layout
# ---------------------------------------------------------------------------

def _dedup_key(c: Constraint) -> tuple:
    """Canonical key — symmetric types collapse mirrored pairs."""
    pair = frozenset([c.target_idx] + c.ref_indices)
    rel = c.relation
    if isinstance(rel, Directional):
        return (type(rel), pair, rel.axis)
    if isinstance(rel, Proximity):
        return (type(rel), pair, rel.axis)
    return (type(rel), c.target_idx, tuple(c.ref_indices))


def extract_constraints(
    positions: torch.Tensor,
    target_indices: list[int],
    object_descs: list[str],
    allowed_types: list[type],
    count: int,
    rng: random.Random,
    cell_size: float = 0.10,
) -> list[Constraint]:
    """Extract up to *count* constraints from the current layout.

    Args:
        positions: ``(N, 3)`` object positions (targets first, then backgrounds).
        target_indices: Indices of target objects in *positions*.
        object_descs: Description per object (``len == N``).
        allowed_types: Relation classes to sample from.
        count: Desired number of constraints.
        rng: Random generator.
        cell_size: Grid cell size in metres (for proximity thresholds).
    """
    allowed = set(allowed_types)
    candidates: list[Constraint] = []

    need_pairwise = allowed & {Directional, Proximity}
    need_triplet = allowed & {Comparative, Betweenness}

    for tidx in target_indices:
        t_desc = object_descs[tidx]
        others = [i for i in range(positions.shape[0]) if i != tidx]

        if need_pairwise:
            for ridx in others:
                r_desc = object_descs[ridx]
                if Directional in allowed:
                    candidates.extend(_make_directional(
                        tidx, ridx, positions, t_desc, r_desc))
                if Proximity in allowed:
                    candidates.extend(_make_proximity(
                        tidx, ridx, positions, t_desc, r_desc, cell_size))

        if need_triplet and len(others) >= 2:
            for i, a in enumerate(others):
                for b in others[i + 1:]:
                    a_desc, b_desc = object_descs[a], object_descs[b]
                    if Comparative in allowed:
                        candidates.extend(_make_comparative(
                            tidx, a, b, positions, t_desc, a_desc, b_desc))
                    if Betweenness in allowed:
                        candidates.extend(_make_betweenness(
                            tidx, a, b, positions, t_desc, a_desc, b_desc))

        if Ordinal in allowed:
            candidates.extend(_make_ordinal(tidx, positions, t_desc))

    # Deduplicate, shuffle, trim
    seen: set[tuple] = set()
    unique: list[Constraint] = []
    for c in candidates:
        key = _dedup_key(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)

    assert len(unique) >= count, f"No enough unique constraints ({len(unique)}) for requested count ({count})"
    rng.shuffle(unique)
    return unique[:count]
