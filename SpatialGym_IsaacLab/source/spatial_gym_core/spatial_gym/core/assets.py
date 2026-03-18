"""Asset management — manifest loading and path resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class AssetEntry:
    """Single asset record from a manifest file.

    Attributes:
        id: Unique identifier within the manifest group.
        usd: Absolute path to the USD file (resolved during loading).
        meta: Arbitrary task-specific metadata from the manifest.
    """

    id: str
    usd: str
    meta: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def get_default_assets_dir() -> Path:
    """Resolve the root assets data directory.

    Resolution order:
        1. ``SPATIAL_GYM_ASSETS_DIR`` env var (absolute or relative to CWD).
        2. Auto-detect: ``SpatialGym_IsaacLab/assets/data/`` via this file's location.

    Returns:
        Absolute path to the assets data directory.

    Raises:
        FileNotFoundError: If the resolved directory does not exist.
    """
    env_val = os.environ.get("SPATIAL_GYM_ASSETS_DIR")
    if env_val:
        assets_dir = Path(env_val).resolve()
    else:
        # __file__ is core/assets.py -> parents[4] is SpatialGym_IsaacLab/
        assets_dir = Path(__file__).resolve().parents[4] / "assets" / "data"

    if not assets_dir.is_dir():
        raise FileNotFoundError(f"Assets directory not found: {assets_dir}")
    return assets_dir


def load_manifest(
    manifest_path: str,
    assets_dir: Path | None = None,
) -> dict[str, list[AssetEntry]]:
    """Load a manifest JSON and resolve USD paths to absolute.

    Args:
        manifest_path: Path relative to ``assets_dir``
            (e.g. ``"figural/objaverse_test/manifest.json"``).
        assets_dir: Override for the assets root.
            Defaults to ``get_default_assets_dir()``.

    Returns:
        Dict mapping group names to lists of ``AssetEntry``.
        Example: ``{"objects": [AssetEntry(id="block", usd="/abs/block.usd", meta={})]}``.
    """
    if assets_dir is None:
        assets_dir = get_default_assets_dir()

    full_path = assets_dir / manifest_path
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
