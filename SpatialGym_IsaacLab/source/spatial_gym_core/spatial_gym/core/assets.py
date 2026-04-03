"""Manifest loading, USD path resolution, and asset selection utilities.

Supports both USD and GLB assets. GLB files are automatically converted to
normalized USD on first load (cached alongside the GLB).
"""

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


def _check_glb_cached_usd(glb_path: str) -> str:
    """Return the cached USD path for a GLB (same name, .usd suffix).

    Raises FileNotFoundError if the cached USD doesn't exist. Run
    ``generate_objaverse_glb.py`` to create cached USDs from GLBs.
    """
    usd = Path(glb_path).with_suffix(".usd")
    if not usd.exists():
        raise FileNotFoundError(
            f"No cached USD for {Path(glb_path).name}. "
            f"Run: python assets/utils/generate_objaverse_glb.py"
        )
    return str(usd)


def load_manifest(manifest_path: str | Path) -> dict[str, list[AssetEntry]]:
    """Load manifest JSON, resolving asset paths relative to the manifest's directory.

    Supports both ``"usd"`` and ``"glb"`` fields. GLB entries are auto-converted
    to normalized USD on first load (cached next to the GLB).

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
            entry_id = entry.pop("id")
            if "glb" in entry:
                glb_rel = entry.pop("glb")
                glb_abs = str((manifest_dir / glb_rel).resolve())
                usd_abs = _check_glb_cached_usd(glb_abs)
                entry.pop("usd", None)
            else:
                usd_rel = entry.pop("usd")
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
