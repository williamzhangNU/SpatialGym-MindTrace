"""Enumerate every table / desk asset across the three SpatialGym scene datasets.

Pure-python (no Isaac Sim imports) so it can be run and inspected standalone.
Each table is described by a :class:`TableAsset`; ``render_tables.py`` dispatches
on ``kind``:

- ``mesh``  — interioragent per-object USD, referenced directly.
- ``gltf``  — scenesmith furniture, glTF visual mesh referenced directly.
- ``scene`` — internscenes-gen; the table lives inside ``composed_scene.usd`` and
              is isolated by toggling prim visibility.

Run directly to print an inventory::

    python table_sources.py --data-root /home/user/jingwen/Data/test_subset
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

# A "table" here is any furniture with a usable flat top surface (tables, desks,
# nightstands, benches, stools) — anything an object could be staged on.

# interioragent type prefixes (exact match — the Kujiale taxonomy is clean, so
# this avoids false hits like ``table_lamp`` / ``tablecloth``).
_INTERIORAGENT_TABLE_TYPES = {"table", "desk", "dining_table", "stool"}

# scenesmith furniture folder names are free-form; match by keyword but drop
# seating with backrests that merely contain the substring (e.g. ``desk_chair``).
_TABLE_KEYWORDS = ("table", "desk", "nightstand", "bench", "stool")
_NOT_TABLE_KEYWORDS = ("chair", "lamp", "cloth", "rug")

_TRAILING_DIGITS_RE = re.compile(r"_\d{4,}$")
_TYPE_SUFFIX_RE = re.compile(r"^(.+)_(\d+)$")


def _is_table_keyword(name: str) -> bool:
    n = name.lower()
    if any(bad in n for bad in _NOT_TABLE_KEYWORDS):
        return False
    return any(k in n for k in _TABLE_KEYWORDS)


@dataclass
class TableAsset:
    """One renderable table, with everything the renderer needs to load it."""

    dataset: str          # interioragent | internscenes-gen | scenesmith
    category: str         # table | desk | dining_table | console_table | ...
    scene_id: str         # source scene identifier within the dataset
    kind: str             # mesh | gltf | scene
    asset_path: str       # USD/glTF to reference, or composed_scene.usd for `scene`
    model_uid: str = ""   # internscenes-gen only: layout model_uid (prim lookup)
    layout_id: int = -1   # internscenes-gen only: layout entry id

    @property
    def label(self) -> str:
        """Short human label used in logs / HTML captions."""
        return f"{self.scene_id} · {self.category}"

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "category": self.category,
            "scene_id": self.scene_id,
            "kind": self.kind,
            "asset_path": self.asset_path,
            "model_uid": self.model_uid,
            "layout_id": self.layout_id,
        }


def discover_interioragent_tables(root: Path) -> list[TableAsset]:
    """Per-object mesh USDs under ``kujiale_*/Meshes/<type>_<digits>.usd``."""
    out: list[TableAsset] = []
    for meshes_dir in sorted(root.glob("kujiale_*/Meshes")):
        scene_id = meshes_dir.parent.name
        for usd in sorted(meshes_dir.glob("*.usd")):
            m = _TYPE_SUFFIX_RE.match(usd.stem)
            if not m:
                continue
            category = m.group(1).lower()
            if category not in _INTERIORAGENT_TABLE_TYPES:
                continue
            out.append(TableAsset(
                dataset="interioragent", category=category, scene_id=scene_id,
                kind="mesh", asset_path=str(usd.resolve()),
            ))
    return out


def discover_scenesmith_tables(root: Path) -> list[TableAsset]:
    """SceneSmith ``furniture`` SDFs; render the sibling glTF visual mesh."""
    out: list[TableAsset] = []
    pattern = "*/scene_*/room_*/generated_assets/furniture/sdf/*/*.sdf"
    for sdf in sorted(root.glob(pattern)):
        folder = sdf.parent.name
        semantic = _TRAILING_DIGITS_RE.sub("", folder) or folder
        if not _is_table_keyword(semantic):
            continue
        gltf = sdf.with_suffix(".gltf")
        if not gltf.is_file():
            siblings = sorted(sdf.parent.glob("*.gltf"))
            if not siblings:
                continue
            gltf = siblings[0]
        parts = sdf.relative_to(root).parts  # (subset, scene_xxx, room_*, ...)
        scene_id = f"{parts[0]}/{parts[1]}/{parts[2]}"
        out.append(TableAsset(
            dataset="scenesmith", category=semantic, scene_id=scene_id,
            kind="gltf", asset_path=str(gltf.resolve()),
        ))
    return out


def discover_internscenes_tables(root: Path) -> list[TableAsset]:
    """InternScenes-Gen tables — layout entries whose ``category`` is table/desk."""
    out: list[TableAsset] = []
    for layout_path in sorted(root.glob("*/*/layout.json")):
        scene_dir = layout_path.parent
        composed = scene_dir / "composed_scene.usd"
        if not composed.is_file():
            continue
        scene_id = f"{scene_dir.parent.name}/{scene_dir.name}"
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        for ent in layout:
            category = str(ent.get("category", "")).strip().lower()
            if category not in ("table", "desk"):
                continue
            out.append(TableAsset(
                dataset="internscenes-gen", category=category, scene_id=scene_id,
                kind="scene", asset_path=str(composed.resolve()),
                model_uid=str(ent.get("model_uid", "") or ""),
                layout_id=int(ent.get("id", -1)),
            ))
    return out


def discover_all_tables(data_root: Path) -> list[TableAsset]:
    """Enumerate tables from all three datasets under ``data_root``."""
    data_root = Path(data_root)
    tables: list[TableAsset] = []
    tables += discover_interioragent_tables(data_root / "interioragent")
    tables += discover_internscenes_tables(data_root / "internscenes-gen")
    tables += discover_scenesmith_tables(data_root / "scenesmith")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="List all table assets.")
    parser.add_argument(
        "--data-root", type=str,
        default="/home/user/jingwen/Data/test_subset",
        help="Root containing interioragent / internscenes-gen / scenesmith.",
    )
    args = parser.parse_args()

    tables = discover_all_tables(Path(args.data_root))
    by_ds: dict[str, list[TableAsset]] = {}
    for t in tables:
        by_ds.setdefault(t.dataset, []).append(t)

    for dataset, items in by_ds.items():
        print(f"\n=== {dataset}: {len(items)} tables ===")
        for t in items:
            print(f"  [{t.kind:5s}] {t.label}")
    print(f"\nTOTAL: {len(tables)} tables")


if __name__ == "__main__":
    main()
