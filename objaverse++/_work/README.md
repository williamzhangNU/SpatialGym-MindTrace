# objaverse++ asset pipeline

Filters single-object meshes from the Objaverse++ annotation set, converts them to
normalized USD for SpatialGym figural tasks, and packs them into an `obj_NNNN` asset
set that is copied into `SpatialGym_IsaacLab/assets/data/figural/objaverse++/`.

Scripts live in two places:
- Upstream filter / download in the parent dir `objaverse++/`
  (`split_json.py`, `select_json.py`, `download.py`)
- Conversion / preview / packing in this dir `_work/`

## Layout

Inputs (not committed)
- `../annotated_800k.json` — Objaverse++ annotations, ~800k entries; provide it yourself.
- glbs are fetched via the objaverse API into `~/.objaverse/hf-objaverse-v1/glbs/`
  (local machine cache, outside the repo).

Hand-curated data (committed; this is the pipeline's source of truth — expensive to redo)
- `selection.json` — `{existing_uids: 49, new_selected: 100}`, the chosen candidate set.
- `glb_paths.json` — `{uid: absolute glb path}`, the input index for conversion.
- `selected.json` — `{ticked: 37, unticked, n_ticked, n_total: 149}`, the final picks
  after reviewing previews.
- `shifted_picks.json` — `{shifted, dropped}`, pick-adjustment record.

Derived outputs (not committed; see `.gitignore`)
- `staging/` (~891M, converted USD), `final_pack/`, `previews/`, `*_thumbs*/`,
  `task_previews/`, `*.log`.

## Environment

- Scripts that start a `SimulationApp` (`convert_glbs.py`, `render_previews.py`,
  `render_figural.py`) must run under the Isaac Sim python (`import isaacsim` available).
- Scripts that only depend on `pxr` (`assemble_pack.py`, `rename_pack.py`) run fine
  under the `spatial_gym` conda env.

## Flow

### Upstream (`../`, plain python)
1. `split_json.py` — split annotated_800k.json into 2000-entry shards for browsing.
2. `select_json.py` — filter `is_scene=false & score>2 & is_multi_object=false`
   into `select_data_800k.json` (the candidate pool).
3. `download.py` — same filter + `random.sample(seed=42)`, downloads glbs via the
   objaverse API into `downloaded_glbs/`.

> Note: `download.py` samples only 30 by default; the actual selection raised the
> sample count and iterated over several review rounds, landing on
> `_work/selection.json`'s `new_selected` (100) + `glb_paths.json`.

### Convert / pick (`_work/`)
4. `convert_glbs.py` (Isaac python) — reads `selection.json[new_selected]` + `glb_paths.json`.
   For each glb: asset_converter -> raw USD (embedded textures) -> wrap under `/Root` ->
   iteratively compute the bbox, translate to center, and scale to a max half-extent of 0.8
   -> `staging/<uid>.usd` + `staging/_raw/` + `staging/manifest.json`. Non-converging
   objects are recorded under the manifest's `failed` list.
   - args: `--target-half 0.8 --center-tol 0.02 --half-tol 0.02 --max-iter 2`
5. `render_previews.py` (Isaac python) — renders one PNG per USD (staging + existing
   objaverse++) into `previews/` for visual review.
6. Review previews by eye and pick -> produces `selected.json` (`ticked` = keep) and
   `shifted_picks.json`.

### Pack (`_work/`, pxr)
7. `assemble_pack.py` — reads `selected.json[ticked]` + the existing pack manifest +
   the staging manifest, copies the ticked USD + `_raw` + textures into `final_pack/`,
   writes a manifest, and runs a bbox check (rejects `max_half > 0.81` or `drift > 0.02`).
8. `rename_pack.py` — renames the assets in `final_pack/` to `obj_NNNN` (existing first,
   new second), updating the wrapper references, texture names, the texture paths inside
   `_raw`, and the manifest (keeping `original_id`).

The resulting `final_pack/` is what gets copied into `assets/data/figural/objaverse++/`.

## Not part of this pipeline (kept as tools)
- `render_figural.py` — figural-wide thumbnails (clevr / random_shapes / spatial_relation /
  mr_studio); unrelated to objaverse++ selection.
- `run_all_previews.sh` — MentalRotation random-agent smoke run (writes `task_previews/`).

## Removed
- `retry.py` (one-off hardcoded re-render of 3 failed thumbnails)
- `render.log` / `render_figural.log` / `run_all.log` (transient logs)
