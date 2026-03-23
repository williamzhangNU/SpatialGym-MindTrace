"""Scan directories for .usd files and write a manifest.json for load_manifest().

Usage: python generate_manifest.py dir1 [dir2 ...] [-o manifest.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _parse_meta(stem: str) -> dict:
    """Extract metadata from ``d{N}_sample{M}`` naming convention."""
    m = re.match(r"d(\d+)_sample(\d+)", stem)
    if m:
        return {"difficulty": int(m.group(1)), "sample": int(m.group(2))}
    return {}


def _collect_entries(
    asset_dirs: list[Path], manifest_dir: Path, group: str,
) -> dict[str, list[dict]]:
    """Collect USD entries from asset directories with paths relative to manifest_dir."""
    entries: list[dict] = []
    for asset_dir in asset_dirs:
        asset_dir = asset_dir.resolve()
        usd_files = sorted(asset_dir.glob("*.usd"))
        if not usd_files:
            print(f"Warning: no .usd files in {asset_dir}, skipping")
            continue

        for usd in usd_files:
            rel_path = usd.relative_to(manifest_dir)
            entry: dict = {"id": usd.stem, "usd": str(rel_path)}
            entry.update(_parse_meta(usd.stem))
            entries.append(entry)

    if not entries:
        raise FileNotFoundError("No .usd files found in any of the given directories")
    return {group: entries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate asset manifest JSON.")
    parser.add_argument("dirs", nargs="+", type=Path, help="Directories containing .usd files.")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output manifest path. Default: manifest.json in the first dir.")
    parser.add_argument("--group", default="objects", help="Manifest group name (default: objects).")
    args = parser.parse_args()

    asset_dirs = [d.resolve() for d in args.dirs if d.is_dir()]
    if not asset_dirs:
        print("Error: none of the given paths are directories")
        return

    out_path: Path = args.output.resolve() if args.output else asset_dirs[0] / "manifest.json"
    manifest_dir = out_path.parent
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = _collect_entries(asset_dirs, manifest_dir, args.group)

    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    n = len(manifest[args.group])
    print(f"Wrote {out_path} ({n} entries)")


if __name__ == "__main__":
    main()
