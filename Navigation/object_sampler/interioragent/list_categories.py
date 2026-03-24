#!/usr/bin/env python3
"""
Scan InteriorAgent-style scene folders: parse the root *.usda for object Xform prims.

Each prim name like mirror_0002 maps to object type "mirror" (prefix before _<digits>).
Counts follow the same spirit as internscenes/list_categories.py (instance counts per type).

Pure Python (no Isaac Sim). USD payload files under Meshes/ are not opened; only the
authoring layer text is scanned.

Examples:
    python list_usda_object_types.py
    python list_usda_object_types.py --root /home/user/jingwen/Data/interioragent
    python list_usda_object_types.py --root /path/to/test_subset/interioragent
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

# Top-level Xform definition in a .usda text layer.
_XFORM_DEF_RE = re.compile(r'^\s*def Xform\s+"([^"]+)"\s*(\(|$)')
# mirror_0002 -> mirror; ceiling_light_0001 -> ceiling_light
_TYPE_SUFFIX_RE = re.compile(r"^(.+)_(\d+)$")


def _prim_name_to_object_type(prim_name: str) -> str | None:
    """Return normalized type string, or None if the prim name is not object_NNNN."""
    if prim_name == "Root":
        return None
    m = _TYPE_SUFFIX_RE.match(prim_name)
    if not m:
        return None
    return m.group(1).strip().lower()


def _parse_usda_object_types(usda_path: Path) -> Counter[str]:
    """Count object types from all matching Xform prim names in one USDA file."""
    text = usda_path.read_text(encoding="utf-8", errors="replace")
    counts: Counter[str] = Counter()
    for line in text.splitlines():
        m = _XFORM_DEF_RE.match(line)
        if not m:
            continue
        prim_name = m.group(1)
        ot = _prim_name_to_object_type(prim_name)
        if ot:
            counts[ot] += 1
    return counts


def _find_scene_usda(scene_dir: Path) -> Path | None:
    """Pick kujiale_XXXX/kujiale_XXXX.usda or the first *.usda in the folder."""
    if not scene_dir.is_dir():
        return None
    preferred = scene_dir / f"{scene_dir.name}.usda"
    if preferred.is_file():
        return preferred
    usdas = sorted(scene_dir.glob("*.usda"))
    return usdas[0] if usdas else None


def discover_scene_dirs(root: Path, scene_prefix: str = "kujiale_") -> list[Path]:
    """Immediate subdirs under root that contain a scene root *.usda (InteriorAgent kujiale_*)."""
    out: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if scene_prefix and not p.name.startswith(scene_prefix):
            continue
        if _find_scene_usda(p) is not None:
            out.append(p)
    return out


def main() -> int:
    this_dir = Path(__file__).resolve().parent
    default_root = Path("/home/user/jingwen/Data/interioragent")

    parser = argparse.ArgumentParser(description="List object types from InteriorAgent USDA layers.")
    parser.add_argument(
        "--root",
        type=str,
        default=str(default_root),
        help=f"InteriorAgent root with kujiale_* scene folders (default: {default_root})",
    )
    parser.add_argument(
        "--scene-prefix",
        type=str,
        default="kujiale_",
        help="Only scan subdirectories whose name starts with this prefix (default: kujiale_). Use empty string for all dirs with a .usda.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="JSON output path (default: interioragent/outputs/object_type_inventory.json)",
    )
    parser.add_argument(
        "--list-file",
        type=str,
        default="",
        help="Text file: one object type per line (default: same stem as JSON -> .types.txt)",
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    scene_prefix: str = args.scene_prefix

    out_dir = this_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.output).expanduser().resolve() if args.output else (out_dir / "object_type_inventory.json")
    if args.list_file:
        out_list = Path(args.list_file).expanduser().resolve()
    else:
        out_list = out_json.with_suffix(".types.txt")

    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")

    scene_dirs = discover_scene_dirs(root, scene_prefix=scene_prefix)
    if not scene_dirs:
        raise FileNotFoundError(f"No scene subdirs with a .usda under {root}")

    global_counts: Counter[str] = Counter()
    per_scene: dict[str, Counter[str]] = {}
    scenes_read: list[str] = []
    scenes_missing: list[str] = []

    for scene_dir in scene_dirs:
        sid = scene_dir.name
        usda = _find_scene_usda(scene_dir)
        if usda is None:
            scenes_missing.append(sid)
            continue
        c = _parse_usda_object_types(usda)
        per_scene[sid] = c
        global_counts.update(c)
        scenes_read.append(sid)

    types_sorted = sorted(global_counts.items(), key=lambda x: (-x[1], x[0]))
    payload: dict = {
        "source_root": str(root),
        "scene_prefix_filter": scene_prefix,
        "parsing_notes": (
            "Types are derived from def Xform \"<name>\" where <name> matches <prefix>_<digits>. "
            "Includes architectural prims (wall_*, floor_*, etc.) if named that way in the layer."
        ),
        "scenes_read": scenes_read,
        "scenes_missing_usda": scenes_missing,
        "unique_type_count": len(global_counts),
        "types": [{"name": name, "count": count} for name, count in types_sorted],
        "per_scene": {k: dict(sorted(v.items(), key=lambda x: x[0].lower())) for k, v in sorted(per_scene.items())},
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [name for name, _ in sorted(global_counts.items(), key=lambda x: x[0])]
    out_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"root={root}")
    print(f"scenes_read={len(scenes_read)} {scenes_read}")
    if scenes_missing:
        print(f"scenes_missing_usda={scenes_missing}")
    print(f"unique_types={len(global_counts)} total_instances={sum(global_counts.values())}")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
