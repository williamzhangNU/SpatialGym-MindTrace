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
      bake_scene_lighting.py        ← bake dataset-specific lights into 3rd-party scene USDs
      camera_relocalization/        ← Camera Relocalization task-specific preprocessing (not a generator)
```

Dependencies: generators → `common`; figural generators → `figural/primitives`; never cross categories.

**`generators/common.py`** — low-level USD API helpers; no Isaac Lab / Omniverse dependencies.

| Symbol | Description |
|---|---|
| `create_stage(path)` | Create a Z-up, SI-unit stage with `/Root` Xform. Returns `(stage, root)`. |
| `create_material(stage, path, color, roughness, metallic)` | Define a `UsdPreviewSurface` material. |
| `write_mesh(stage, prim_path, trimesh, position)` | Write a flat-shaded `UsdGeom.Mesh` from a trimesh. |
| `bind_material(prim, material)` | Apply `MaterialBindingAPI` and bind. |
| `write_manifest(output_dir, entries)` | Write `manifest.json`. Returns the path. |

---

## Usage

All asset types share one entry point:

```bash
python assets/utils/generate_asset.py <type> [options]
```

| Type | Category | Task | Docs |
|---|---|---|---|
| `clevr` | figural | perspective-taking / mental-rotation | [figural/README.md](generators/figural/README.md#clevr) |
| `random_blocks` | figural | mental-rotation | [figural/README.md](generators/figural/README.md#random_blocks) |
| `spatial_relation` | figural | spatial-relation | [figural/README.md](generators/figural/README.md#spatial_relation) |
| `voxelize` | figural | mesh → voxel USD conversion | [figural/README.md](generators/figural/README.md#voxelize) |
| `bake_scene_lighting` | environmental | bake lights into 3rd-party scene USDs | [environmental/README.md](generators/environmental/README.md#bake_scene_lighting) |

Run `python assets/utils/generate_asset.py <type> --help` for full per-type option listings.

### Building a manifest from existing USDs

```bash
python assets/utils/generate_manifest.py <dir> [<dir> ...] [-o manifest.json]
```

---

## Adding a New Generator

1. Pick the right category sub-package (`figural/` for tabletop, `environmental/` for navigation).
2. Drop in a module exposing `add_args(parser: argparse.ArgumentParser) -> None` and `run(args: argparse.Namespace) -> None`.
3. Register it in that category's `__init__.py::GENERATORS` dict.
4. Document flags/vocabulary in the category's `README.md`.

The top-level `generators/__init__.py` merges category dicts automatically — no change needed there.
