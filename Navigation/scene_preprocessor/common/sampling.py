"""Category-priority round-robin object sampling."""

from __future__ import annotations

import random
from typing import Any


def sample_targets(
    prims: list[dict[str, Any]],
    max_targets: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample up to max_targets objects with category-diversity-first round-robin.

    Each category gets one slot per round before any category gets a second.
    Category order and within-category order are both randomised by rng to
    prevent alphabetical or size bias.

    Args:
        prims: List of prim dicts, each must have a "category" key.
        max_targets: Maximum number of objects to return.
        rng: Seeded Random instance for reproducibility.

    Returns:
        Sampled subset of length <= min(max_targets, len(prims)).
    """
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for p in prims:
        by_cat.setdefault(p["category"], []).append(p)

    cats = list(by_cat.keys())
    rng.shuffle(cats)
    for cat in cats:
        rng.shuffle(by_cat[cat])

    iters = {cat: iter(by_cat[cat]) for cat in cats}
    selected: list[dict[str, Any]] = []

    while len(selected) < max_targets:
        advanced = False
        for cat in cats:
            if len(selected) >= max_targets:
                break
            try:
                selected.append(next(iters[cat]))
                advanced = True
            except StopIteration:
                pass
        if not advanced:
            break

    return selected
