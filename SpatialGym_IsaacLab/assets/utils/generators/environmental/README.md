# Environmental Asset Generators

Navigation-scale asset utilities for the `spatial_gym_environmental` extension.

See [../../README.md](../../README.md) for the unified CLI, manifest format, and
asset conventions.

---

## `camera_relocalization/` — task-specific preprocessing

The Camera Relocalization task needs offline walkable-grid extraction,
difficulty scoring, and a task-specific manifest — none of which produce USDs,
so they are **not** registered as generators. They live in the
[`camera_relocalization/`](camera_relocalization/README.md) subfolder and are
invoked directly.

Pipeline order (see that folder's README for details):

1. Download 3rd-party scene data (interioragent / internscenes / scenesmith).
2. Run `run_preprocess.sh` → walkable grids + difficulty scores per scene.
3. Run `generate_camera_reloc_manifest.py` → runtime manifest.
