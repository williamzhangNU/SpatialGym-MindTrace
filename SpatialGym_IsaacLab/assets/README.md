# SpatialGym Assets

## Directory Structure

```
assets/
├── README.md
├── data/                    ← USDs, textures, manifests
│   ├── figural/
│   │   └── objaverse_test/
│   │       ├── manifest.json
│   │       ├── *.usd
│   │       └── textures/
│   ├── environmental/
│   └── common/
└── utils/                   ← manifest generators, etc.
```

## Assets Directory Setup

The data directory is resolved in this order:

1. **Environment variable** `SPATIAL_GYM_ASSETS_DIR` (absolute or relative to CWD).
2. **Auto-detect**: `SpatialGym_IsaacLab/assets/data/` based on `core/assets.py` location.

```bash
# Absolute (recommended)
export SPATIAL_GYM_ASSETS_DIR=/data/spatial_gym_assets

# Relative (resolved against CWD)
export SPATIAL_GYM_ASSETS_DIR=./my_assets
```

## Manifest Format

Each task's assets are described by a `manifest.json` co-located with the USD files under `data/<scale>/<task>/manifest.json`.

```json
{
  "objects": [
    {"id": "block_01", "usd": "block_01.usd", "difficulty": 1},
    {"id": "block_02", "usd": "objects/block_02.usd"}
  ],
  "scenes": [
    {"id": "tabletop", "usd": "scenes/tabletop.usd"}
  ]
}
```

### Reserved group keys

| Key | Purpose |
|:---|:---|
| `objects` | Task objects spawned per env via `MultiUsdFileCfg` |
| `scenes` | Background/ground/light scene USDs |

Other group keys are free-form per task.

### Path resolution

`usd` values are **relative to the manifest file's parent directory**. After `load_manifest()`, all `AssetEntry.usd` fields are absolute paths.

```
get_default_assets_dir()                             -> /data/assets/data       (absolute)
  + manifest_path="figural/objaverse_test/manifest.json"
  -> /data/assets/data/figural/objaverse_test/manifest.json             (absolute)
    + entry.usd="block_01.usd"
    -> /data/assets/data/figural/objaverse_test/block_01.usd            (absolute)
```

### Fields

- `id` (required): Unique identifier within the group.
- `usd` (required): Relative path to the USD file.
- Any extra fields become `AssetEntry.meta` dict entries.

## Adding New Assets

1. Place USD files under `assets/data/<scale>/<task>/`.
2. Add or update `manifest.json` in the same directory — one JSON line per asset, zero Python changes.
3. Use scripts in `assets/utils/` to generate manifests from file listings.
