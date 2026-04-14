"""Manifest loading and USD path resolution."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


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
    manifest_path: str | Path,
    group: str = "scenes",
    filter_fn: Callable[[AssetEntry], bool] | None = None,
) -> list[AssetEntry]:
    """Load manifest and return a flat list of entries, optionally filtered.

    Args:
        manifest_path: Path to the manifest JSON.
        group: Key in the manifest dict to select (default ``"scenes"``).
        filter_fn: Optional predicate; only entries for which it returns
            ``True`` are included. Receives the fully resolved
            :class:`AssetEntry`.

    Returns:
        Flat list of :class:`AssetEntry` objects from the requested group.
    """
    manifest = load_manifest(manifest_path)
    entries = manifest.get(group, [])
    if filter_fn is not None:
        entries = [e for e in entries if filter_fn(e)]
    return entries
