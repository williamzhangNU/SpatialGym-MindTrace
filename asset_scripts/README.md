# Asset Generation Scripts

Standalone Isaac Sim scripts for generating and preprocessing assets used by SpatialGym tasks. These run **outside** the Isaac Lab environment and produce USD files consumed by `SpatialGym_IsaacLab/assets/`.

## Directory Structure

```
asset_scripts/
  generate_clevr_object.py   # CLEVR object USD generation (trimesh meshes)
  generate_random_shapes.py  # Random composite shape USD generation
  mental_rotation/           # Random shape prototyping for mental rotation
  random_scene/              # CLEVR-style tabletop scene generation
  folding/                   # Cube net folding visualization
```

## Top-level Scripts

| Script | Purpose |
|--------|---------|
| `generate_clevr_object.py` | Generate CLEVR-style multi-object USD scenes (spheres, cylinders, cubes with bright colors). Uses trimesh for smooth rendering. |
| `generate_random_shapes.py` | Generate random composite shapes from unit cubes and export as USD. |

```bash
python asset_scripts/generate_clevr_object.py -o assets/data/clevr_objects -n 150 -d 1 2 3 --seed 42 --manifest
python asset_scripts/generate_random_shapes.py -o assets/data/random_shapes -n 50 --seed 42 --manifest
```

## mental_rotation

| Script | Purpose |
|--------|---------|
| `random_shape.py` | Procedurally generate random composite shapes from unit cubes |
| `save_random_shapes_usd.py` | Batch-generate shapes and save as USD files |

## random_scene

| Script | Purpose |
|--------|---------|
| `clevr_config.py` | CLEVR vocabulary: shapes, sizes, colors, materials |
| `create_clevr_objects.py` | Create individual CLEVR objects with materials |
| `place_objects.py` | Collision-aware random placement on a tabletop |
| `render.py` | Multi-viewpoint rendering of a scene |
| `scene_clevr.py` | End-to-end scene assembly and rendering pipeline |

## folding

| Script | Purpose |
|--------|---------|
| `cube_net_utils.py` | Enumerate and manipulate cube net configurations |
| `fold_cube_0.py` | Animate folding a 2D net into a 3D cube |
| `mental_folding.py` | Full mental folding task: render net, fold, ask questions |

## Note

Copies of `generate_clevr_object.py` and `generate_random_shapes.py` also live in `SpatialGym_IsaacLab/assets/utils/` for use by the Isaac Lab asset pipeline.
