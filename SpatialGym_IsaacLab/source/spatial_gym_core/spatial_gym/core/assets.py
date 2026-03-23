"""Manifest loading and USD path resolution."""

from __future__ import annotations

import json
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
