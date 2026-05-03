"""Manifest loading, USD path resolution, and asset selection utilities."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .utils.seed import derive_seed


@dataclass(frozen=True)
class AssetEntry:
    """Asset record. ``usd`` is a path str, or a dict like ``{"target": ..., "background": ...}``."""

    id: str
    usd: str | dict[str, str]
    meta: dict = field(default_factory=dict)


def load_manifest(manifest_path: str | Path) -> dict[str, list[AssetEntry]]:
    """Load manifest JSON; resolve USD paths relative to the manifest's directory."""
    full_path = Path(manifest_path).resolve()
    manifest_dir = full_path.parent

    with open(full_path) as f:
        raw: dict[str, list[dict]] = json.load(f)

    result: dict[str, list[AssetEntry]] = {}
    for group_name, entries in raw.items():
        group: list[AssetEntry] = []
        for entry in entries:
            usd_raw = entry.pop("usd")
            entry_id = entry.pop("id")
            if isinstance(usd_raw, dict):
                usd_abs: str | dict[str, str] = {
                    k: str((manifest_dir / v).resolve())
                    for k, v in usd_raw.items()
                }
            else:
                usd_abs = str((manifest_dir / usd_raw).resolve())
            group.append(AssetEntry(id=entry_id, usd=usd_abs, meta=entry))
        result[group_name] = group
    return result


def select_and_flatten_assets(
    manifest_path: str,
    num_variations: int,
    num_repeats: int,
    seed: int,
    group: str = "objects",
    filter_fn: Callable[[AssetEntry], bool] = lambda _: True,
) -> tuple[list[AssetEntry], list[str] | dict[str, list[str]]]:
    """Sample K assets from manifest group, repeat each B times → K×B per-env lists.

    ``usd_paths`` mirrors ``entry.usd``: ``list[str]`` for str, ``dict[str, list[str]]``
    for dict (same keys, e.g. ``{"target": [...], "background": [...]}``).

    Args:
        manifest_path: Path to the manifest JSON.
        num_variations: K — number of distinct variations to sample.
        num_repeats: B — repeats per variation.
        seed: Base seed for reproducible sampling.
        group: Manifest group name to sample from.
        filter_fn: Predicate over ``AssetEntry``; defaults to accept-all.

    Returns:
        ``(entries_per_env, usd_paths)``, both length K×B.

    Raises:
        ValueError: If ``num_variations`` exceeds the filtered pool size.
    """
    manifest = load_manifest(manifest_path)
    rng = random.Random(derive_seed(seed, "asset"))
    pool = [e for e in manifest[group] if filter_fn(e)]
    if num_variations > len(pool):
        raise ValueError(
            f"num_variations={num_variations} > pool size {len(pool)} (group={group!r})."
        )
    selected = rng.sample(pool, num_variations)

    entries_per_env: list[AssetEntry] = []
    for entry in selected:
        entries_per_env.extend([entry] * num_repeats)

    # Build usd_paths: flat list for str, keyed dict of lists for dict
    first_usd = selected[0].usd if selected else ""
    if isinstance(first_usd, dict):
        usd_paths: dict[str, list[str]] = {k: [] for k in first_usd}
        for entry in selected:
            for k in usd_paths:
                usd_paths[k].extend([entry.usd[k]] * num_repeats)
    else:
        usd_paths: list[str] = []
        for entry in selected:
            usd_paths.extend([entry.usd] * num_repeats)

    return entries_per_env, usd_paths
