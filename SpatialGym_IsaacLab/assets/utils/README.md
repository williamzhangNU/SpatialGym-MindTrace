# Asset Generation

Unified CLI + category-organised generator packages for SpatialGym USD assets.
Manifest format, path resolution, and asset conventions live in
[`../README.md`](../README.md) — this README only covers the tooling.

## Python Environment

Asset generation requires `usd-core`, which **conflicts with Isaac Sim's bundled
pxr/USD runtime**. Do **not** install `usd-core` into the Isaac Sim env — use a
separate conda env dedicated to asset generation, with `trimesh` and `usd-core`
installed there.

---

## Code Structure

```
assets/utils/
  generate_asset.py                 ← unified CLI dispatcher
  generate_manifest.py              ← build manifest.json from a directory of USDs
  generators/
    common.py                       ← cross-category USD helpers (stage / material / mesh / manifest)
    figural/                        ← tabletop-asset generators  (→ see figural/README.md)
      primitives.py                 ← shared shape/color/material vocabulary + placement
      clevr.py
      random_blocks.py
      spatial_relation.py
      voxelize_usd.py               ← mesh-USD → voxel-USD converter
    environmental/                  ← navigation-asset generators  (→ see environmental/README.md)
      camera_relocalization/        ← Camera Relocalization task-specific preprocessing (not a generator)
```

Dependencies: generators → `common`; figural generators → `figural/primitives`; never cross categories.

---

## Usage

All asset types share one entry point (run from `SpatialGym_IsaacLab/`):

```bash
python assets/utils/generate_asset.py <type> [options]
python assets/utils/generate_asset.py <type> --help     # per-type flags
```

| Type | Category | Task | Docs |
|---|---|---|---|
| `clevr` | figural | perspective-taking / mental-rotation | [figural/README.md](generators/figural/README.md#clevr) |
| `random_blocks` | figural | mental-rotation | [figural/README.md](generators/figural/README.md#random_blocks) |
| `spatial_relation` | figural | spatial-relation | [figural/README.md](generators/figural/README.md#spatial_relation) |
| `voxelize` | figural | mesh → voxel USD conversion | [figural/README.md](generators/figural/README.md#voxelize) |

```bash
python assets/utils/generate_asset.py clevr            -o assets/data/clevr_objects    -n 150 -d 1 2 3 --manifest
python assets/utils/generate_asset.py random_blocks    -o assets/data/random_shapes    -n 50  -d 1     --manifest
python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100
python assets/utils/generate_asset.py voxelize         -o assets/data/figural/voxel    --input assets/data/figural/assets --workers 4
```

### Building a manifest from existing USDs

```bash
python assets/utils/generate_manifest.py <dir> [<dir> ...] [-o manifest.json]
```

### Environmental scene preprocessing

The Camera Relocalization task ships an offline preprocessing pipeline
(walkable grids, difficulty-scored (init, goal) pairs, runtime manifest)
instead of a generator. Raw scene data is fetched via
[`assets/download.sh`](../README.md#download-pre-built-assets):

```bash
bash assets/download.sh camera_relocalization           # test_subset
bash assets/download.sh camera_relocalization --full    # full 311 GB
```

Then run the preprocessing pipeline — see
[`generators/environmental/camera_relocalization/README.md`](generators/environmental/camera_relocalization/README.md)
for the full workflow and JSON output schemas.

---

## Adding a New Generator

1. Pick the right category sub-package (`figural/` for tabletop, `environmental/` for navigation).
2. Drop in a module exposing `add_args(parser: argparse.ArgumentParser) -> None` and `run(args: argparse.Namespace) -> None`.
3. Register it in that category's `__init__.py::GENERATORS` dict.
4. Document flags/vocabulary in the category's `README.md`.

The top-level `generators/__init__.py` merges category dicts automatically — no change needed there.
