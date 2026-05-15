# Environmental Asset Generators

Navigation-scale asset utilities for the `spatial_gym_environmental` extension.

See [../../README.md](../../README.md) for the unified CLI, manifest format, and
asset conventions.

## Layout

```
environmental/
├── walkable_grid/              # shared: scene USD → walkable_cells.json + PNG
├── precompute_state_graph.py   # shared phase-1: state graph + FOV + pair candidates
└── camera_relocalization/      # CR phase-2 + manifest builder
    ├── precompute_cr_difficulty.py
    ├── batch_precompute.py
    ├── generate_camera_reloc_manifest.py
    └── run_preprocess.sh
```

Phase-1 (`precompute_state_graph.py`) outputs `visibility.json`,
`fov_cells.json`, and `pair_candidates.json` per scene — consumed by each
task's phase-2 script (CR's `precompute_cr_difficulty.py` here, NPD's future
`precompute_npd_demo.py`).

---

## `camera_relocalization/` — task-specific preprocessing

The Camera Relocalization task needs offline walkable-grid extraction,
difficulty scoring, and a task-specific manifest — none of which produce USDs,
so they are **not** registered as generators. They live in the
[`camera_relocalization/`](camera_relocalization/README.md) subfolder and are
invoked directly.

Pipeline order (see that folder's README for details):

1. Download 3rd-party scene data (interioragent / internscenes / scenesmith).
2. Run `run_preprocess.sh` → walkable grids + state graph + CR pairs per scene.
3. Run `generate_camera_reloc_manifest.py` → runtime manifest.
