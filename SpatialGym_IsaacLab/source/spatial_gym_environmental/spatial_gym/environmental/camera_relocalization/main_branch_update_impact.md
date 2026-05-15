# Main Branch Update — Impact on camera_relocalization

> Sync date: 2026-05-13
> Source: `/home/user/SpatialGym-main` (post `cdf569a` "minor update"; includes PR #11 py_clean + PR #12 py_feature)
> PR notes: `/home/user/changes.md`

This doc captures **everything that changed in `camera_relocalization` because of the senior's main-branch refactor**, so we know what to validate before re-submitting the PR.

---

## Files touched by the sync

| File | Change | Impact |
|---|---|---|
| `camera_relocalization_env.py` | **major rewrite** | new state API; new VLM base class |
| `camera_relocalization_env_cfg.py` | minor (prompt template) | uses `ACTION_HELP_TEMPLATE` from constants |
| `camera_relocalization_metrics.py` | metric I/O channel | reads `fov_iou` from `traj[-1]["extras"]` not `info` |
| `constants.py` | + `PoseState`, + `ACTION_HELP_TEMPLATE`, ACTION_RE tightened | new `StateNode` subclass for state-API |
| `__init__.py` | + FD-MC gym registration | new `SpatialGym-CameraRelocalization-FD-MC-v0` ID |
| `camera_relocalization_graph.py` | **new file** | required for FD-MC; defines state/action graph |
| `navigation_utils.py` | unchanged | still used as-is |
| `scene_utils.py` | unchanged | still used as-is |

---

## 1. State API refactor (the big one)

**Old (jingwen branch pre-sync)**: env did `_pre_physics_step(actions)` and manually called `_write_camera_poses` + `sim.step` + `_render_warmup`.

**New (post-sync)**: env implements `step_states(actions)` only. The base class lifecycle (`step_states → _step_info merge → commit_states → _render_warmup`) runs automatically.

### What we have now

```python
class CameraRelocalizationEnv(BaseSpatialEnv):
    def step_states(self, actions):
        # Compute new pos / yaw; mutate self._pos_idx, self._yaw_idx
        # Return side effects via dict
        return {"action_failed": self._move_blocked}

    def get_states(self, env_ids=None) -> list[PoseState]:
        return PoseState.from_tensors(
            {"pos_ix": self._pos_idx[:, 0], "pos_iy": self._pos_idx[:, 1],
             "yaw_idx": self._yaw_idx},
            self._to_env_ids(env_ids),
        )

    def set_states(self, states, env_ids=None):
        ids = self._to_env_ids(env_ids)
        packed = PoseState.to_tensors(states, self.device)
        self._pos_idx[ids, 0] = packed["pos_ix"]
        self._pos_idx[ids, 1] = packed["pos_iy"]
        self._yaw_idx[ids] = packed["yaw_idx"]

    def commit_states(self, env_ids=None):
        ids = self._to_env_ids(env_ids)
        self._write_camera_poses(ids)
```

- `_pre_physics_step` is GONE from `CameraRelocalizationEnv` (base provides it).
- `_reset_idx` now calls `self.commit_states(env_ids_t)` + `self._sync_and_render()` instead of writing camera poses manually + stepping sim.
- Goal-image render in `_reset_idx` uses `to_uint8_rgb()` from `core.utils.image`.

### Carry-over points for our look + sequence-action plan (novel_path)

When we implement `look` (read-without-step) in novel_path, the pattern is:
1. `step_states` returns `{"action_failed": bool, "extras": {"look_count": int}}`
2. base merges these into `_step_info`
3. our env's `_get_dones` can write `_step_info["success"]` + `_step_info["extras"]`

Action-sequence-per-turn (our spec) doesn't conflict with this API since `step_states` already takes `actions: Tensor[N, K]` — we just expand columns to encode the sequence. **But the action vector shape is fixed per env**, so multi-action sequences need either:
- (a) variable-length encoding (column = action index, multiplier = step count) — same as `move_forward [N]` does today
- (b) split sequence into multiple base-env steps before returning to orchestrator

This is an **implementation-time decision** (tracker_implementation_notes.md I-4).

---

## 2. VLM env base class refactor

**Old**: `class CameraRelocalizationVLMEnv(BaseVLMEnv)`
**New**: `class CameraRelocalizationVLMEnv(BaseMultiTurnVLMEnv)`

`BaseVLMEnv` is now a minimal ABC (just protocol). `BaseMultiTurnVLMEnv` is the new concrete base for multi-turn tasks.

### Differences

| Old `BaseVLMEnv` | New `BaseMultiTurnVLMEnv` |
|---|---|
| `sample_random_action(env_idx)` | `sample_random_action(env_idx, rng: random.Random)` |
| internal `self._rng` per VLM env | per-env RNG owned by `RandomProxyAgent` (`cfg.seed`-derived) |
| `_extract_images` returns uint8 via inline conversion | uses `to_uint8_rgb()` from `core.utils.image` |
| no `<answer>` tag handling | base `get_system_prompt()` auto-appends `<answer>...</answer>` instructions |
| `parse_action` reads raw text | recommend using `extract_answer_tag(text)` first |

### Specific changes in our `parse_action`

```python
# OLD
match = ACTION_RE.search(text.strip())

# NEW
scope = extract_answer_tag(text) or text   # prefers <answer>...</answer>
match = ACTION_RE.search(scope.strip())
```

`ACTION_RE` now uses `\b...\b` word boundaries (`r"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?"`) to prevent prefix matches like `"reveal"` matching `"revealed"`.

---

## 3. Metrics: `fov_iou` channel change

**Old**: env wrote `fov_iou` into `info` directly; metrics read `info.get("fov_iou", 0.0)`.

**New**: env writes `fov_iou` into `_step_info["extras"]`; orchestrator records `trajectory[-1]["extras"]["fov_iou"]`; metrics read `traj[-1].get("extras", {}).get("fov_iou", 0.0)`.

```python
# camera_relocalization_env._get_dones:
self._step_info["extras"] = {"fov_iou": fov_iou}

# camera_relocalization_metrics.compute:
fov_iou = traj[-1].get("extras", {}).get("fov_iou", 0.0)
```

Existing trajectory JSON files written **before the sync** have `fov_iou` at the trajectory-top-level, NOT under `extras`. The new metrics reader **will not be able to read them** — they'd silently return 0.0.

→ If we re-run eval baselines (gpt-5.4, gemini), the trajectory JSON schema will be different from old saved ones. Old + new can't mix.

---

## 4. New: FD-MC support (Forward Dynamics — Multiple Choice)

`__init__.py` now registers a second gym ID:

```python
gym.register(
    id="SpatialGym-CameraRelocalization-FD-MC-v0",
    entry_point=f"{__name__}.camera_relocalization_env:CameraRelocalizationEnv",
    kwargs={
        "env_cfg_entry_point": "...:CameraRelocalizationEnvCfg",
        "task_graph_entry_point": "...:CameraRelocalizationGraph",
        "fd_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsMCCfg",
        "vlm_cfg_entry_point": "spatial_gym.core.dynamics:VLMForwardDynamicsMCEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

`camera_relocalization_graph.py` (new) declares the `(state, action)` topology so FD-MC can generate distractors.

**FD-MC is opt-in** — the multi-turn `SpatialGym-CameraRelocalization-v0` ID still works. We don't need to use FD-MC for our re-PR, but the graph file must exist for main-branch parity.

---

## 5. Prompt template change

**Old** (jingwen) — inline:
```
move_forward [N] — move N×{step}m forward (default 1)
turn_left        — rotate 90° counterclockwise
...
```

**New** — shared `ACTION_HELP_TEMPLATE` in `constants.py`:
```python
ACTION_HELP_TEMPLATE: str = (
    "  move_forward [N] — move N×{step}m forward (default 1). "
    "Blocked by walls / furniture (no-op).\n"
    ...
)
```

`camera_relocalization_env_cfg.py` does:
```python
system_prompt_template = (
    f"{ACTION_HELP_TEMPLATE}\n"
    "  done             — declare your current view matches the goal.\n\n"
    ...
)
```

Note "Blocked by walls / furniture (no-op)" was added — agent gets the rule explicitly.

---

## Things we should re-verify before re-PRing

| Check | What to do |
|---|---|
| **Random rollout works** | `python tests/smoke_test.py --task SpatialGym-CameraRelocalization-v0 --headless env.manifest=...` |
| **FD-MC smoke works** | `python scripts/run_forward_dynamics.py --task SpatialGym-CameraRelocalization-FD-MC-v0 --agent random --headless` |
| **GPT-5.4 / Gemini baseline** | re-run on a small subset (3 scenes × 2 difficulties) and compare success / FOV-IoU to pre-sync numbers |
| **Trajectory JSON schema** | confirm metrics reader picks up `fov_iou` from `extras` (run gpt eval → inspect saved JSON) |
| **`<answer>` tag** | confirm VLM responses are getting the tag (the new `with_answer_tag` appends the instruction) |
| **`tests_jingwen/`** | check `render_internscenes_grey_bg.py`, `diag_*.py` etc. — they import `CameraRelocEnvCfg` (alias?) — actual class is `CameraRelocalizationEnvCfg`. **Probably broken** even pre-sync; verify before relying on them |

---

## Things that DID NOT change (sanity)

- `navigation_utils.py` (BFS, `apply_forward_tensor`, `sample_pair_for_tier`) — bit-identical
- `scene_utils.py` (lighting presets, `load_variation`, `VisibilityData`) — bit-identical
- Difficulty scoring (`DIFFICULTY_D_RANGES`, `_CONSTRAINTS`, `DIFFICULTY_MAX_STEPS`) — bit-identical
- Preprocessor pipeline (under `Navigation/` and `assets/utils/generators/environmental/camera_relocalization/`) — bit-identical
- visibility.json / walkable_cells.json / difficulty_scores.json schemas — bit-identical

So preprocessed test_subset data + uploaded HF dataset stay valid; no need to re-run preprocess.

---

## Outstanding decisions

1. **Re-PR strategy**: do we cherry-pick our camera_reloc tier changes onto a new branch off the synced main? Or rebase the existing `jingwen-clean` branch?
2. **Trajectory backward compat**: do we keep a fallback in metrics for old `info["fov_iou"]` layout, or just declare clean break?
3. **FD-MC for camera_reloc**: graph is in place; should we validate the FD path actually works (recipe #1 from `doc/dynamics/debugging-recipes.md`)?
