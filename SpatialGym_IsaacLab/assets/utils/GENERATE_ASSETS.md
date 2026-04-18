# Asset Generation

## Python Environment

```bash
cd SpatialGym_IsaacLab
conda activate spatial_gym
```

If the environment was created before these packages were added to `setup_isaac.sh`, install them once:

```bash
conda activate spatial_gym && pip install trimesh usd-core
```

> **Dependency sources in `setup_isaac.sh`:**
> `pxr` → `usd-core` pip (`cmd_extras`) · `trimesh` → `cmd_extras`

---

## Code Structure

```
assets/utils/
  generate_asset.py              ← unified entry point
  generators/
    common.py              ← shared: USD stage/material/mesh/bind + manifest writing
    clevr.py               ← CLEVR multi-object scenes
    random_blocks.py       ← random connected-block shapes
    spatial_relation.py    ← spatial relation scene pairs
```

**`generators/common.py`** — operates on an open `Usd.Stage`; no Isaac Lab dependencies.

| Function | Description |
|---|---|
| `create_stage(path)` | Create Z-up, SI-unit stage with `/Root` Xform. Returns `(stage, root)`. |
| `create_material(stage, path, color, roughness, metallic)` | Define a `UsdPreviewSurface` material. |
| `write_mesh(stage, prim_path, trimesh, position)` | Write a flat-shaded `UsdGeom.Mesh` from a trimesh. |
| `bind_material(prim, material)` | Apply `MaterialBindingAPI` and bind. |
| `write_manifest(output_dir, entries)` | Write `manifest.json`. Returns the path. |

---

## Usage

All asset types are generated through a single entry point:

```
python assets/utils/generate_asset.py <type> [options]
```

| Type | Task | Description |
|---|---|---|
| `clevr` | perspective-taking / mental-rotation | CLEVR multi-object scenes |
| `random_blocks` | mental-rotation | Random connected-block shapes |
| `spatial_relation` | spatial-relation | Scene pairs (targets + background) |

Run `python assets/utils/generate_asset.py <type> --help` for full option listing.

### `clevr` — CLEVR multi-object scenes

| Flag | Default | Description |
|---|---|---|
| `-o / --output` | *(required)* | Output directory |
| `-n / --count` | `10` | Number of USDs |
| `-d / --difficulty` | `1 2 3` | Object count per scene: 1→3-4, 2→5-6, 3→7-8 |
| `--seed` | `42` | Random seed |
| `--manifest` | off | Write `manifest.json` |

**Vocabulary:** shapes `cube/sphere/cylinder` · 8 colors · sizes `small(r=0.18)/large(r=0.28)` · materials `rubber/metal`

```bash
python assets/utils/generate_asset.py clevr -o assets/data/clevr_objects -n 150 -d 1 2 3 --manifest
```

### `random_blocks` — Random connected-block shapes

| Flag | Default | Description |
|---|---|---|
| `-o / --output` | *(required)* | Output directory |
| `-n / --count` | `10` | Number of USDs |
| `-d / --difficulty` | `1 2 3` | Block count: 1→4, 2→6, 3→8 |
| `--seed` | `42` | Random seed |
| `--cube-size` | `0.4` | Cube side length in metres |
| `--color R G B` | `0.0 0.78 1.0` | Diffuse RGB (0–1), default = cyan |
| `--no-edges` | off | Omit black wireframe edges |
| `--manifest` | off | Write `manifest.json` |

```bash
python assets/utils/generate_asset.py random_blocks -o assets/data/random_shapes -n 50 -d 1 --manifest
```

### `spatial_relation` — Spatial relation scene pairs

Always writes `manifest.json`.

| Flag | Default | Description |
|---|---|---|
| `-o / --output` | `assets/data/spatial_relation` | Output directory |
| `-n / --count` | `20` | Number of scenes |
| `--seed` | `42` | Random seed |
| `-d / --difficulty` | `1 2 3` | 1→(2t,2-3b) · 2→(2-3t,2-4b) · 3→(3-4t,3-4b) |
| `--num-targets MIN MAX` | per difficulty | Override target count range |
| `--num-backgrounds MIN MAX` | per difficulty | Override background count range |
| `--grid-size` | `7` | Grid size for cell-clearance check |

**Vocabulary:** shapes `sphere/cube/cylinder` · 8 colors (incl. brown/gray) · sizes `small/medium/large` (bounding sphere < 0.10 m) · materials `metal/rubber`

```bash
python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100
```

---

## Using Assets in SpatialGym Tasks

All tasks load assets through a **manifest file** (`manifest.json`).
Pass its path to the env config:

```python
cfg = PerspectiveTakingEnvCfg(
    manifest="assets/data/clevr_objects/manifest.json",
    num_variations=50,   # K distinct asset variations
    num_repeats=1,       # B evaluations per variation → num_envs = K × B
)
```

### Manifest format

```jsonc
{
  "objects": [
    { "id": "d1_sample0000", "usd": "d1_sample0000.usd", "difficulty": 1, ... }
  ]
}
```

`select_and_flatten_assets(manifest, K, B, seed)` in `spatial_gym.core.assets`
samples K entries and repeats each B times to produce the full `num_envs = K × B` asset list.

### Asset conventions

- **Origin**: `/Root` Xform is the default prim.
- **Up axis / units**: Z-up, metres (SI).
- **No lighting or camera**: provided by the env's `SceneCfg`.
- **Rigid body**: added at load time via `MultiUsdFileCfg`; assets contain geometry and materials only.
