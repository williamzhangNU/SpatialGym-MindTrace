"""Manifest loading, USD path resolution, and asset selection utilities."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .utils.seed import derive_seed


@dataclass(frozen=True)
class AssetEntry:
    """Single asset record: id, absolute USD path, and optional metadata."""

    id: str
    usd: str
    meta: dict = field(default_factory=dict)


def load_manifest(manifest_path: str | Path) -> dict[str, list[AssetEntry]]:
    """Load manifest JSON, resolving USD paths relative to the manifest's directory.

    Args:
        manifest_path: Path to the manifest JSON (absolute or relative to CWD).

    Returns:
        Dict mapping group names to lists of ``AssetEntry``.
    """
    full_path = Path(manifest_path).resolve()
    manifest_dir = full_path.parent

    with open(full_path) as f:
        raw: dict[str, list[dict]] = json.load(f)

    result: dict[str, list[AssetEntry]] = {}
    for group_name, entries in raw.items():
        group: list[AssetEntry] = []
        for entry in entries:
            usd_rel = entry.pop("usd")
            entry_id = entry.pop("id")
            usd_abs = str((manifest_dir / usd_rel).resolve())
            group.append(AssetEntry(id=entry_id, usd=usd_abs, meta=entry))
        result[group_name] = group
    return result


def select_and_flatten_assets(
    manifest_path: str,
    num_variations: int,
    num_repeats: int,
    seed: int,
    group: str = "objects",
) -> tuple[list[AssetEntry], list[str]]:
    """Sample assets from a manifest and flatten into K×B per-env lists.

    Selects ``min(num_variations, available)`` entries from the manifest group,
    then repeats each entry ``num_repeats`` times (matching the K×B layout).

    Args:
        manifest_path: Path to the manifest JSON.
        num_variations: K — number of distinct variations to sample.
        num_repeats: B — repeats per variation.
        seed: Base seed for reproducible sampling.
        group: Manifest group name to sample from.

    Returns:
        Tuple of (entries_per_env, usd_paths) where both lists have length K×B.
    """
    manifest = load_manifest(manifest_path)
    rng = random.Random(derive_seed(seed, "asset"))
    pool = manifest[group]
    selected = rng.sample(pool, min(num_variations, len(pool)))

    entries_per_env: list[AssetEntry] = []
    usd_paths: list[str] = []
    for entry in selected:
        entries_per_env.extend([entry] * num_repeats)
        usd_paths.extend([entry.usd] * num_repeats)
    return entries_per_env, usd_paths
