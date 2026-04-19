# Figural Asset Generators

Tabletop asset generators for the `spatial_gym_figural` extension. All share the
primitive vocabulary in [`primitives.py`](primitives.py) (shapes, colors,
materials, placement).

See [../../README.md](../../README.md) for the unified CLI, manifest format, and
asset conventions.

## `primitives.py` — shared building blocks

| Symbol | Description |
|---|---|
| `SHAPES`, `COLORS`, `MATERIALS` | Primitive vocabulary (cube / sphere / cylinder · 10 colors · rubber / metal). |
| `make_primitive(shape, half_ext, half_h=None)` | Build a centred trimesh primitive. |
| `write_primitive(stage, prim_path, shape, color, roughness, metallic, half_ext, half_h, base_pos)` | Write a coloured primitive whose bottom rests at `base_pos.z`. |
| `place_objects(rng, radii, *, bound, min_edge_gap, retries, extra_ok)` | Rejection-sample XY centres with edge-to-edge clearance; `extra_ok` gates per-candidate constraints. |

---

## <a name="clevr"></a>`clevr` — CLEVR multi-object scenes

| Flag | Default | Description |
|---|---|---|
| `-o / --output` | *(required)* | Output directory |
| `-n / --count` | `10` | Number of USDs |
| `-d / --difficulty` | `1 2 3` | Object count per scene: 1→3-4, 2→5-6, 3→7-8 |
| `--seed` | `42` | Random seed |
| `--manifest` | off | Write `manifest.json` |

**Vocabulary:** shapes `cube/sphere/cylinder` · 10 colors · radius uniformly sampled from `[0.15, 0.30]` m · materials `rubber/metal`

```bash
python assets/utils/generate_asset.py clevr -o assets/data/clevr_objects -n 150 -d 1 2 3 --manifest
```

---

## <a name="random_blocks"></a>`random_blocks` — Random connected-block shapes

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

---

## <a name="spatial_relation"></a>`spatial_relation` — Spatial relation scene pairs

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

**Vocabulary:** shapes `sphere/cube/cylinder` · 10 colors · sizes `small/large` (two sizes → unambiguous `larger`/`smaller` when a `(shape, color)` pair repeats) · materials `metal/rubber`

**Uniqueness:** every scene samples `(shape, color, size)` triples from the Cartesian product, so no two objects ever match on all three. When the same `(shape, color)` appears twice with different sizes, the manifest adds a `larger` / `smaller` prefix to the description, and the background `prim_name` gets a `_{size}` suffix.

```bash
python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 100
```

---

## <a name="voxelize"></a>`voxelize` — Mesh USD → voxel USD converter

Converts a mesh USD into a `PointInstancer` voxel USD used by voxel-based
figural tasks (e.g. mental rotation, active closure). Auto-detects single-file vs.
directory (batch) mode from `--input`.

| Flag | Default | Description |
|---|---|---|
| `--input` | *(required)* | Input USD file **or** directory (directory → batch mode). |
| `-o / --output` | *(required)* | Output USD file **or** directory (matches `--input` shape). |
| `--resolution` | `32` | Voxel grid resolution. |
| `--fill / --no-fill` | `--fill` | Solid fill vs. surface-only. |
| `--color R G B` | `0.7 0.7 0.7` | Diffuse RGB of the voxel cube prototype. |
| `-n / --count` | *(all)* | Batch: only process this many files (random sample). |
| `--seed` | `None` | Batch: seed for file sampling. |
| `--workers` | `cpu / 2` | Batch: parallel worker processes. |

```bash
# single file
python assets/utils/generate_asset.py voxelize --input mesh.usd --output voxel.usd --resolution 32

# batch mode (auto-detected when --input is a directory)
python assets/utils/generate_asset.py voxelize --input ./meshes/ --output ./voxels/ --workers 4
```

> `usd-core` (the `pxr` used here) conflicts with Isaac Lab / Omniverse's bundled `pxr`.
> Install it in a separate env dedicated to offline asset authoring.
