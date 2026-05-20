# Environmental Asset Generators

Navigation-scale asset utilities for the `spatial_gym_environmental` extension.

See [../../README.md](../../README.md) for the unified CLI, manifest format, and
asset conventions.

## Layout

```text
environmental/
├── walkable_grid/                # shared: scene USD → walkable_cells.json + PNG
├── precompute_state_graph.py     # shared phase-1: state graph + FOV + pair candidates
├── camera_relocalization/        # CR phase-2 + manifest builder
│   ├── precompute_cr_difficulty.py
│   ├── batch_precompute.py
│   ├── generate_camera_reloc_manifest.py
│   └── run_preprocess.sh
└── novel_path_discovery/         # NPD phase-2 + manifest builder
    ├── precompute_npd_demo.py
    ├── generate_npd_manifest.py
    └── run_preprocess.sh
```

Phase-1 (`precompute_state_graph.py`) outputs `visibility.json`,
`fov_cells.json`, and `pair_candidates.json` per scene — consumed by each
task's phase-2 script (CR's `precompute_cr_difficulty.py`, NPD's
`precompute_npd_demo.py`).

---

## Task-specific preprocessing

Neither `camera_relocalization/` nor `novel_path_discovery/` produce USDs (they
emit walkable grids, state graphs, task-specific pair tables, and runtime
manifests), so they are **not** registered as generators. Each folder ships its
own `run_preprocess.sh` driver — see the per-task READMEs for pipeline details.

Pipeline order (per task):

1. Download 3rd-party scene data (interioragent / internscenes / scenesmith).
2. Run `<task>/run_preprocess.sh` → walkable grids + state graph + task pairs.
3. Run `<task>/generate_*_manifest.py` → runtime manifest.
