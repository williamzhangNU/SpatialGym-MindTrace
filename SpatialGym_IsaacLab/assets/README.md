# SpatialGym Assets

```
assets/
├── README.md         ← you are here
├── download.sh       ← fetch figural USDs + build manifest (HuggingFace)
├── data/             ← USDs, textures, manifests (gitignored)
│   ├── figural/
│   ├── environmental/
│   └── common/
└── utils/            ← asset + manifest generators (see utils/README.md)
```

## Download pre-built assets

Fetches figural USDs from `huggingface.co/datasets/spatialgym/assets`, extracts
archives, and writes a merged `manifest.json` under `data/figural/`:

```bash
# from repo root — must be run inside the spatial_gym conda env
bash SpatialGym_IsaacLab/assets/download.sh
# or, equivalently, via the wrapper that activates the env for you
bash setup_isaac.sh assets
```

After the script finishes you should see one subdir per archive (e.g.
`random_shapes_usd/`, `select_objects/`) plus a top-level
`data/figural/manifest.json`. The script prints a USD count per subdir as a
quick sanity check; if a count is ``0`` the archive failed to extract.

## Generate assets locally

For procedurally generated tasks (CLEVR, random blocks, spatial relation, voxelisation),
see [`utils/README.md`](utils/README.md). Generation uses ``usd-core`` and **must**
be run in a separate env from Isaac Sim — the bundled ``pxr`` runtimes conflict.

## Asset conventions

Every USD under `data/` — hand-authored or generated — must follow these:

- **Origin**: `/Root` Xform is the default prim.
- **Up axis / units**: Z-up, metres (SI).
- **No lighting or camera**: provided by the env's `SceneCfg`.
- **Rigid body**: added at load time via `MultiUsdFileCfg`; assets contain geometry and materials only.

## Manifest format

Each task's assets are described by a `manifest.json` co-located with the USD files
under `data/<scale>/<task>/manifest.json`.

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

| Key | Purpose |
|:---|:---|
| `objects` | Task objects spawned per env via `MultiUsdFileCfg` |
| `scenes` | Background/ground/light scene USDs |

Other group keys are free-form per task.

`usd` values are **relative to the manifest file's parent directory**.
`load_manifest()` resolves them to absolute paths:

```
load_manifest("assets/data/figural/objaverse_test/manifest.json")
  manifest dir -> /repo/assets/data/figural/objaverse_test/
    + entry.usd="block_01.usd"
    -> /repo/assets/data/figural/objaverse_test/block_01.usd  (absolute)
```

Required entry fields are `id` and `usd`; any extra fields land in
`AssetEntry.meta`.

## Adding new assets

1. Place USD files under `assets/data/<scale>/<task>/` — author by hand, or
   generate with the tooling under [`utils/`](utils/README.md).
2. Build / refresh `manifest.json`:
   ```bash
   python assets/utils/generate_manifest.py assets/data/figural/random_shapes_usd
   ```
3. Pass the manifest path to the env: `env.manifest=assets/data/figural/manifest.json`.
