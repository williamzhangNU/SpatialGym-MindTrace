# Environmental Asset Generators

Navigation-scale asset utilities for the `spatial_gym_environmental` extension.

See [../../README.md](../../README.md) for the unified CLI, manifest format, and
asset conventions.

---

## <a name="bake_scene_lighting"></a>`bake_scene_lighting` — Bake lighting into scene USDs

Opens each scene USD under `--data-dir` and writes dataset-specific lights
**under the defaultPrim** (so Isaac Lab's `UsdFileCfg` picks them up). Idempotent.
Any scene-level navigation task that consumes 3rd-party scene USDs can reuse it.

| Flag | Default | Description |
|---|---|---|
| `--data-dir` | *(required)* | Root directory containing scene data. |
| `--dataset-type` | all non-interioragent | One of `interioragent` / `internscenes-gen` / `scenesmith`. |
| `--unbake` | off | Remove all `CameraRelocalization_*` prims instead of adding them. |
| `--dry-run` | off | Show what would be done without writing. |

Lighting values (baked exactly as the SceneCfg runtime config):

| Dataset | Lights added |
|---|---|
| `interioragent` | skipped (built-in lights) |
| `internscenes-gen` | DomeLight (i=2.0, e=10.0, white) + DistantLight (i=2.5, e=11.0, rotateXYZ=(25,0,160)) |
| `scenesmith` | DomeLight (i=1.3, e=9.5, peach) + SphereLight point (i=100000, at (4,1,6)) |

```bash
# Bake all non-interioragent scenes
python assets/utils/generate_asset.py bake_scene_lighting --data-dir /path/to/test_subset

# Dry-run first
python assets/utils/generate_asset.py bake_scene_lighting --data-dir /path/to/test_subset --dry-run

# Unbake (remove previously baked CameraRelocalization_* lights)
python assets/utils/generate_asset.py bake_scene_lighting --data-dir /path/to/test_subset --unbake
```

> Requires `pxr` (usd-core). Install in the asset-authoring env, not Isaac Sim.

---

## `camera_relocalization/` — task-specific preprocessing

The Camera Relocalization task needs offline walkable-grid extraction,
difficulty scoring, and a task-specific manifest — none of which produce USDs,
so they are **not** registered as generators. They live in the
[`camera_relocalization/`](camera_relocalization/README.md) subfolder and are
invoked directly.

Pipeline order (see that folder's README for details):

1. Download 3rd-party scene data (interioragent / internscenes / scenesmith).
2. Run `bake_scene_lighting` (this generator) on non-interioragent scenes.
3. Run `run_preprocess.sh` → walkable grids + difficulty scores per scene.
4. Run `generate_camera_reloc_manifest.py` → runtime manifest.
