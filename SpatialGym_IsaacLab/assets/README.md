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
└── utils/                   ← asset + manifest generators (see utils/README.md)
```

### Asset conventions

Every USD under `data/` — hand-authored or generated — must follow these:

- **Origin**: `/Root` Xform is the default prim.
- **Up axis / units**: Z-up, metres (SI).
- **No lighting or camera**: provided by the env's `SceneCfg`.
- **Rigid body**: added at load time via `MultiUsdFileCfg`; assets contain geometry and materials only.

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

`usd` values are **relative to the manifest file's parent directory**. `load_manifest()` resolves them to absolute paths.

```
load_manifest("assets/data/figural/objaverse_test/manifest.json")
  manifest dir -> /repo/assets/data/figural/objaverse_test/
    + entry.usd="block_01.usd"
    -> /repo/assets/data/figural/objaverse_test/block_01.usd  (absolute)
```

### Fields

- `id` (required): Unique identifier within the group.
- `usd` (required): Relative path to the USD file.
- Any extra fields become `AssetEntry.meta` dict entries.

## Adding New Assets

1. Place USD files under `assets/data/<scale>/<task>/` — author by hand, or generate with
   [`utils/README.md`](utils/README.md) (`generate_asset.py clevr | random_blocks | spatial_relation | voxelize`).
2. Generate or update `manifest.json`:
   ```bash
   # Co-located manifest (default: writes manifest.json in the first dir)
   python assets/utils/generate_manifest.py assets/data/figural/random_shapes_usd

   # Custom output location
   python assets/utils/generate_manifest.py assets/data/figural/random_shapes_usd \
       --output assets/data/figural/manifest.json

   # Multiple source directories merged into one manifest
   python assets/utils/generate_manifest.py dir1 dir2 --output out/manifest.json
   ```
3. Pass the manifest path to the env: `env.manifest=assets/data/figural/manifest.json`.
