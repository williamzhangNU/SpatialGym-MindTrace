# Asset Generation

CLI dispatcher + category-organised generator packages for SpatialGym USD assets.
Manifest format and asset conventions live in [`../README.md`](../README.md).

> ``usd-core`` (the ``pxr`` used here) **conflicts** with Isaac Sim's bundled
> runtime. Run generation in a separate conda env with ``trimesh`` + ``usd-core``.

## Usage

All asset types share one entry point (run from `SpatialGym_IsaacLab/`):

```bash
python assets/utils/generate_asset.py <type> [options]
python assets/utils/generate_asset.py <type> --help     # per-type flags
```

| Type | Category | Task | Docs |
|---|---|---|---|
| `clevr` | figural | perspective-taking / mental-rotation | [figural](generators/figural/README.md#clevr) |
| `random_blocks` | figural | mental-rotation | [figural](generators/figural/README.md#random_blocks) |
| `spatial_relation` | figural | spatial-relation | [figural](generators/figural/README.md#spatial_relation) |
| `voxelize` | figural | mesh → voxel USD conversion | [figural](generators/figural/README.md#voxelize) |

```bash
python assets/utils/generate_asset.py clevr            -o assets/data/clevr_objects    -n 150 -d 1 2 3 --manifest
python assets/utils/generate_asset.py random_blocks    -o assets/data/random_shapes    -n 50  -d 1     --manifest
python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100
python assets/utils/generate_asset.py voxelize         -o assets/data/figural/voxel    --input assets/data/figural/assets --workers 4
```

When `-d` lists multiple difficulties, `clevr` and `random_blocks` deterministically
distribute `-n` evenly across them (any remainder goes to the first listed difficulty).

Build a manifest from a directory of existing USDs:

```bash
python assets/utils/generate_manifest.py <dir> [<dir> ...] [-o manifest.json]
```

## Layout

```
utils/
  generate_asset.py            ← CLI dispatcher
  generate_manifest.py         ← scan dirs → manifest.json
  generators/
    common.py                  ← shared USD helpers (stage / mesh / material / manifest)
    figural/                   ← tabletop generators  → figural/README.md
    environmental/             ← navigation tooling   → environmental/README.md
```

Per-category READMEs document the generator vocabulary, flags, and example
commands. ``generators/common.py`` is the only cross-category dependency;
generators never import across categories.

## Adding a new generator

1. Pick the category sub-package (`figural/` or `environmental/`).
2. Add a module exposing `add_args(parser)` and `run(args)`.
3. Register it in that category's `__init__.py::GENERATORS`.
4. Document flags in the category README.
