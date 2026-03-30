"""CLEVR Spatial — procedural scene generation (sampling, placement, relationships).

Pure-logic module with no Isaac Sim dependencies. Generates scene descriptors
that the environment translates into sim assets.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from .constants import (
    COLOR_NAMES,
    COLORS_RGB,
    DIRECTION_VECS,
    MARGIN,
    MATERIAL_PROPS,
    MATERIALS,
    MAX_OBJECTS,
    MAX_RETRIES,
    MIN_DIST,
    MIN_OBJECTS,
    PLACEMENT_BOUND,
    SHAPES,
    SIZE_TO_RADIUS,
)


@dataclass
class CLEVRObject:
    """A single CLEVR object with all visual and spatial properties."""

    index: int
    shape: str
    size: str
    material: str
    color: str
    radius: float = 0.0
    position: tuple[float, float] = (0.0, 0.0)

    @property
    def height(self) -> float:
        """Object half-height (center z above ground)."""
        return self.radius

    @property
    def position_3d(self) -> tuple[float, float, float]:
        """World-space center; bottom sits on z=0 ground."""
        return (self.position[0], self.position[1], self.height)

    @property
    def description(self) -> str:
        """Human-readable description, e.g. 'small red metal cube'."""
        return f"{self.size} {self.color} {self.material} {self.shape}"

    def to_dict(self) -> dict:
        """Serialisable record."""
        return {
            "index": self.index,
            "shape": self.shape,
            "size": self.size,
            "material": self.material,
            "color": self.color,
            "color_rgb": list(COLORS_RGB[self.color]),
            "roughness": MATERIAL_PROPS[self.material][0],
            "metallic": MATERIAL_PROPS[self.material][1],
            "radius": self.radius,
            "position_xy": list(self.position),
            "position_3d": list(self.position_3d),
        }


@dataclass
class CLEVRScene:
    """A complete CLEVR scene with objects and spatial relationships."""

    seed: int
    objects: list[CLEVRObject] = field(default_factory=list)
    relationships: dict[str, list[list[int]]] = field(default_factory=dict)

    @property
    def num_objects(self) -> int:
        return len(self.objects)


# ---------------------------------------------------------------------------
# Sampling & placement
# ---------------------------------------------------------------------------

def sample_objects(rng: random.Random, num_objects: int | None = None) -> list[CLEVRObject]:
    """Sample random CLEVR objects (positions unset)."""
    n = num_objects if num_objects is not None else rng.randint(MIN_OBJECTS, MAX_OBJECTS)
    objs: list[CLEVRObject] = []
    for i in range(n):
        size = rng.choice(list(SIZE_TO_RADIUS.keys()))
        objs.append(CLEVRObject(
            index=i,
            shape=rng.choice(SHAPES),
            size=size,
            material=rng.choice(MATERIALS),
            color=rng.choice(COLOR_NAMES),
            radius=SIZE_TO_RADIUS[size],
        ))
    return objs


def place_objects(objects: list[CLEVRObject], rng: random.Random) -> bool:
    """Assign (x, y) positions with collision avoidance. Returns True on success."""
    placed: list[tuple[float, float, float]] = []
    for obj in objects:
        for _ in range(MAX_RETRIES):
            x = rng.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            y = rng.uniform(-PLACEMENT_BOUND, PLACEMENT_BOUND)
            valid = True
            for px, py, pr in placed:
                dx, dy = x - px, y - py
                dist = math.sqrt(dx * dx + dy * dy)
                if dist - obj.radius - pr < MIN_DIST:
                    valid = False
                    break
                for dvec in DIRECTION_VECS.values():
                    margin_val = dx * dvec[0] + dy * dvec[1]
                    if 0 < margin_val < MARGIN:
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                placed.append((x, y, obj.radius))
                obj.position = (x, y)
                break
        else:
            return False
    return True


def compute_relationships(objects: list[CLEVRObject], eps: float = 0.15) -> dict[str, list[list[int]]]:
    """Pairwise spatial relationships. ``rels[dir][i]`` = objects in that direction from i."""
    rels: dict[str, list[list[int]]] = {}
    for name, dvec in DIRECTION_VECS.items():
        rels[name] = []
        for i, o1 in enumerate(objects):
            related = []
            p1 = np.array(o1.position)
            for j, o2 in enumerate(objects):
                if i == j:
                    continue
                diff = np.array(o2.position) - p1
                if float(np.dot(diff, dvec)) > eps:
                    related.append(j)
            rels[name].append(sorted(related))
    return rels


def build_scene(seed: int, num_objects: int | None = None) -> CLEVRScene:
    """Generate one CLEVR scene with placed objects and relationships."""
    rng = random.Random(seed)
    for _ in range(100):
        objs = sample_objects(rng, num_objects)
        if place_objects(objs, rng):
            break
    else:
        raise RuntimeError(f"Failed to place objects after 100 attempts (seed={seed})")

    rels = compute_relationships(objs)
    return CLEVRScene(seed=seed, objects=objs, relationships=rels)
