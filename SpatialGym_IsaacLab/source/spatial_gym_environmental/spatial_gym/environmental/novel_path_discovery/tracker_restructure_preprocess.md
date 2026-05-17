# Preprocess Restructure — `omni_vis` + `best_yaw` 上移到 shared phase-1

> **目的**：把现在 CR phase-2 持有的两个 quality filter（`omni_vis ≥ 150` 位置过滤 + `best_yaw_for_pos` 单 yaw 选择）上移到 **shared phase-1 (`precompute_state_graph.py`)**，让 NPD 也自动享受 informative-pose filtering，消除当前 NPD HTML 里出现的"init 朝墙"等低质 pair。
>
> **写于 2026-05-16，Phase E 之前**。锁定后跟 user 对齐再实现。

---

## §0 改动总览（先看这个）

| 文件 | 改动类型 | 备注 |
|---|---|---|
| `assets/utils/generators/environmental/precompute_state_graph.py` | **加 filter 逻辑** | 加 omni_vis + best_yaw 计算；filter `pair_candidates::pairs`；emit `valid_state_indices` 字段；states/W_sums/overlap 保留全集（runtime 需要） |
| `assets/utils/generators/environmental/camera_relocalization/precompute_cr_difficulty.py` | **删 ~30 行** | omni_vis/best_yaw/valid_goals 三段移除；直接读 `pair_candidates::pairs`（已 filter） |
| `assets/utils/generators/environmental/novel_path_discovery/precompute_npd_demo.py` | **不动** | 已经只 consume pair_candidates；filter 上移后 pair pool 自动缩小 |
| `source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_implementation_notes.md` | **更新 spec** | §4.4 / §6.3 / §9 加 omni_vis + best_yaw lock；filter location 由 task phase-2 → shared phase-1 |
| `source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_demo_gen.md` | **加描述** | NPD pair pool 来源加 "best-yaw 过 omni_vis 后的 state subset" 一句 |
| `assets/utils/generators/environmental/{novel_path_discovery,camera_relocalization}/README.md` | **改两处 README** | 把 omni_vis + best_yaw 描述从 CR-only → shared phase-1 |
| `source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/constants.py` | **改 tier thresholds** | re-sweep 13-scene aggregate 后 lock；可能 12.5/15.5 仍 OK 或微调 |

预计代码改动 ~80 行；spec 改动 ~6 段。Refactor 风格而非新功能。

---

## §1 Motivation & Scope

### 1.1 现状（已 audit 过）

**Shared phase-1 (`precompute_state_graph.py`)** — 无任何 quality filter：
- Open positions × 4 yaws → all states (line 350)
- 全状态 FOV ray-cast (line 365)
- 全状态对 BFS + pair 枚举 (line 381) → emit `pair_candidates::pairs` 全部 reachable pairs

**CR phase-2 (`precompute_cr_difficulty.py`)** — 持有 quality filter (line 253-273)：
```python
fov_scores = {s: float(W_sums[i]) for i, s in enumerate(states)}
omni_vis = {pos: sum(fov_scores[(pos, y) for y in 4]) for pos in open_positions}
best_yaw_for_pos = {pos: argmax_y FOV(y) for pos in open_positions}
valid_goal_positions = {pos: omni_vis[pos] >= 150}
valid_goals = [(p.x, p.y, best_yaw[p]) for p in valid_goal_positions]
# BFS goal-by-goal; only emit init pairs where iyaw == best_yaw_for_pos[(iix, iiy)]
```
最终 CR pairs.json 只含 best-yaw × best-yaw 对（per scene ~3000 个）。

**NPD phase-2 (`precompute_npd_demo.py`)** — 无 quality filter：
- Consume `pair_candidates::pairs` 全部 (kujiale_0035: 156K)
- 加 `state_iou ≤ 0.35` + `L_opt ∈ [6, 12]` 过滤 → 64K eligible → 27K accept

**问题**（user 发现）：NPD HTML 第 6421/d3 例显示 init=[54,31,1] yaw=1 朝墙 — preprocess accept 了这个 pair 因为 state_iou ≤ 0.35 通过（FOV 几乎空跟 goal 不重合），但 demo 第一帧 + agent 起始视角是张白墙，对 LLM 几乎无信息。

### 1.2 期望（user 拍板）

- **omni_vis ≥ 150 应在 phase-1**：跟 task 无关，是 quality criterion（drop dead-corner positions）
- **best_yaw_for_pos 应在 phase-1**：让 init/goal 第一帧总是 informative 视角
- **同 CR 一致**：好处对 NPD 等同（first demo keyframe + agent 起始视角 + 最后 demo keyframe 都信息量满）
- **不消耗 agent turn budget**（已 sanity-check）：init.yaw = agent reset 时的 set_states 直接 spawn 朝向，0 cost；goal cell 入即胜，goal.yaw 仅是 demo 最后一帧 viewpoint metadata，agent 实际进 cell 任意 yaw 都行

### 1.3 Out of scope

- ❌ 改 `omni_vis` 阈值（CR locked 150，复用）
- ❌ 改 `state_iou ≤ 0.35` 阈值（locked，单独考虑）
- ❌ 改 `L_opt ∈ [6, 12]` 范围
- ❌ 改 NPD 算法（waypoint k=1 不变）
- ❌ 重 GATE Phase B-end（除非 CR pairs.json 非 bit-identical）
- ❌ 改 visibility.json / fov_cells.json 的 states 集合（CR runtime 需要 4-yaw 全集做 fov_iou 度量；NPD preprocess 需要全集做 path FOV union）

---

## §2 改动详细 — Phase 1: `precompute_state_graph.py`

### 2.1 当前算法步骤

```
load walkable → select open_positions → all_states = pos × 4 yaws (~460 × 4 = 1840)
→ FOV ray-cast (Step 1) → W_matrix + overlap (Step 2)
→ pair enumeration (Step 3) → emit visibility.json + fov_cells.json + pair_candidates.json
```

### 2.2 新算法步骤（diff）

```
load walkable → select open_positions → all_states = pos × 4 yaws
→ FOV ray-cast (Step 1, 不变) → W_matrix + overlap (Step 2, 不变)
+ Step 2.5: compute omni_vis_per_pos = sum(W_sums for 4 yaws of pos)
+ Step 2.6: valid_positions = {pos: omni_vis[pos] >= MIN_OMNI_SCORE}  # 150
+ Step 2.7: best_yaw_for_pos = {pos: argmax_y W_sums[(pos, y)] for pos in valid_positions}
+ Step 2.8: valid_state_indices = sorted([state_to_idx[(p.x, p.y, best_yaw[p])] for p in valid_positions])
→ Step 3: pair enumeration **限制在 valid_state_indices 内**（goal ∈ valid，init ∈ valid）
→ Step 4: emit visibility.json (不变) + fov_cells.json (不变) +
          pair_candidates.json (加 valid_state_indices + omni_vis_threshold to config + n_valid_states/n_valid_positions to stats)
```

### 2.3 Schema diff: `pair_candidates.json`

**Before**:
```json
{
  "config": {camera_height, h_fov_deg, v_fov_deg, grid_step, use_3d_fov,
             move_step, min_open_depth, max_path_len},
  "stats":  {n_positions, n_states, n_pairs, state_iou_p50, state_iou_mean},
  "states": [[ix, iy, yaw], ...],
  "pairs":  [{init_idx, goal_idx, L_opt, state_iou}, ...]
}
```

**After** (additions marked ➕):
```json
{
  "config": {... existing ..., "omni_vis_threshold": 150.0},
  "stats":  {... existing ..., "n_valid_positions": N, "n_valid_states": N_pos},
  "states": [[ix, iy, yaw], ...],
  "valid_state_indices": [int, ...],
  "pairs":  [{init_idx, goal_idx, L_opt, state_iou}, ...]
}
```

`valid_state_indices` 同步存：
- CR phase-2 直接读这个 list，不再自己计算 omni_vis/best_yaw
- NPD phase-2 不需要读（pairs 已经 filter）
- 未来 viz / FD-MC 也可直接读

### 2.4 Schema unchanged: `visibility.json`, `fov_cells.json`

**重要 design decision**：visibility.json / fov_cells.json 仍保留 ALL 4-yaw states，因为：
- **CR runtime** `VisibilityData::score(current_state, goal_state)` 需要 lookup 任意 yaw 的 state（agent 在 turn-N 可能朝任何方向）。如果 visibility.json 只含 best-yaw states，`state_to_idx.get(curr_yaw)` 会 None → score=0.0，runtime fov_iou metric 错。
- **NPD preprocess** `_path_fov_union(demo_path, state_to_fov)` 需要查 demo 路径中所有中间 state 的 FOV（demo 由 waypoint k=1 算法决定 yaw，不一定 best）。fov_cells.json 缺中间 state → KeyError 崩。

所以 visibility.json + fov_cells.json 完全不动。只 `pair_candidates::pairs` 缩减 + 加 `valid_state_indices`。

### 2.5 Stats / log 增减

新 log 行（mirror CR 当前 phase-2 行为）：
```
{N_valid_positions} valid positions / {N_open_positions} open (omni ≥ {MIN_OMNI:.0f})
{N_valid_states} valid states (best-yaw per pos)
```

### 2.6 Code 改动估计

| 段 | LOC 增减 |
|---|---|
| 加 `MIN_OMNI_SCORE = 150.0` constant | +2 |
| 加 omni_vis / best_yaw / valid_state_indices 计算 | +20 |
| `_enumerate_pairs` 加 `valid_indices_set` 参数 + filter | +5 |
| `_write_pair_candidates` 加 `valid_state_indices` 字段 dump | +5 |
| Config + stats 加字段 | +4 |
| **Total** | **~36 行** |

---

## §3 改动详细 — Phase 2 CR: `precompute_cr_difficulty.py`

### 3.1 删 omni_vis / best_yaw / valid_goals 三段（~30 行）

删 line 253-276 块（omni_vis dict / best_yaw_for_pos dict / valid_goal_positions / valid_goals / log）。

### 3.2 改主循环 — 用 `pair_candidates::pairs`（已 filter）

**改前**: 主循环 `for goal in valid_goals:` 每个 valid goal 跑 reverse_bfs + iterate dist_map.items()。

**改后**: 读 `pair_candidates::pairs`（已 filter 到 valid × valid），直接 iterate 计算 D-score：

```python
# Load filtered candidate pairs from pair_candidates.json
with open(pc_json) as f:
    pc_data = json.load(f)
candidate_pairs = pc_data.get("pairs", [])
valid_state_indices = pc_data.get("valid_state_indices", [])

# Cache reverse-BFS per unique goal (path reconstruction needs parent map).
goals_seen: dict[int, dict] = {}
for cand in candidate_pairs:
    gi = int(cand["goal_idx"])
    if gi not in goals_seen:
        goal_state = states[gi]
        dist_map, parent_map = _reverse_bfs(goal_state, adjacency, _MAX_PATH_LEN)
        rel_lookup = overlap[gi] / safe_sums
        goals_seen[gi] = {"dist_map": dist_map, "parent_map": parent_map,
                          "rel_lookup": rel_lookup}
    g = goals_seen[gi]
    ii = int(cand["init_idx"])
    init = states[ii]
    if init not in g["dist_map"]: continue
    path = _reconstruct_path(init, g["parent_map"])
    if len(path) < 2: continue
    path_idx = [state_to_idx[s] for s in path]
    d_score, path_len = _d_score(path_idx, gi, W_matrix, W_sums, g["rel_lookup"])
    pre_d_values.append(d_score)
    pre_len_values.append(path_len)
    tier = _assign_tier(d_score, path_len)
    if tier is None: continue
    pairs.append({...})
```

### 3.3 简化 stats 段

`n_goals` / `n_goal_positions` 现在从 `valid_state_indices` derived：
```python
"n_goals": len(set(int(p["goal_idx"]) for p in candidate_pairs)),
"n_goal_positions": pc_data["stats"].get("n_valid_positions", 0),
```

### 3.4 Bit-identical 验证策略 (BLOCKING)

**Phase B-end USER GATE 0 lock**：CR `kujiale_0035` pairs.json = **3331 pairs** (Phase B-end 验过 bit-identical to main baseline)。

新 phase-1 + 简化 phase-2 跑完后 **必须 bit-identical**。因为：
- 同 `min_fov_score=150` 阈值
- 同 `best_yaw = argmax_y W_sums[(pos, y)]` 公式
- 同 BFS 算法 / tie-break ordering / D-score formula
- 同 tier assignment 公式

任何 diff = 实现错。Diff 不通过则 rollback。

### 3.5 Code 改动估计

| 段 | LOC 增减 |
|---|---|
| 删 omni_vis / best_yaw / valid_goals 块 | -30 |
| 加 candidate_pairs 主循环 + goals_seen cache | +25 |
| 改 stats 段 | -5 / +5 |
| **Total** | **~-5 行（净减）** |

---

## §4 改动详细 — Phase 2 NPD: `precompute_npd_demo.py`

**Code 不动**。但行为变化：

### 4.1 行为变化

**Before**: `_load_pair_candidates` returns (states, pairs)，pairs 含全 1840×1840 reachable pairs。NPD pre-filter `state_iou ≤ 0.35 + L_opt ∈ [6,12]` 后 ~64K eligible → ~27K accept (kujiale_0035)。

**After**: `_load_pair_candidates` 读到的 pairs 已经 best-yaw × best-yaw filter 过（~115 × 115 = 13K reachable）。同 pre-filter → ~3K eligible → ~1.5K accept (estimate)。

### 4.2 Tier 阈值 re-sweep

**必须 re-sweep**。原 12.5/15.5 是基于 327K 全 yaw pair 分布 calibrated。新 pair pool ~25K best-yaw × best-yaw，d_score 分布会偏移：
- L_demo 公式 = ⌈1.5×L_opt⌉ ~ ⌊1.75×L_opt⌋ 不变
- fov_iou 公式不变
- 但 valid 内 state 都是 informative pos → demo path 经过 informative state 概率更高 → path FOV 跟 corridor FOV 重合度可能更高 → fov_iou 偏高 → d_score 偏低

**Re-sweep workflow** (Phase 1+CR phase-2 跑完后立刻做):
1. 全 13 scene rerun NPD phase-2
2. 算 d_score 全集分布 + 1/3 1/3 1/3 split 的 best int + .5 threshold pair
3. 跟 user 确认 thresholds → lock 进 `constants.py + tracker_diff_metrics.md + build_validate_pipeline_npd.py`

### 4.3 Accept rate 期望

- 全 yaw 版 ~42-50% accept rate (eligible → accept after waypoint k=1)
- best-yaw 版 expect 45-55% accept rate（同算法 + 同 shape constraints）

如 accept rate < 30% 或 > 70% 要 investigate。

### 4.4 Schema unchanged: `<scene>/novel_path_discovery/pairs.json`

字段全 11 个不变。size 缩 ~13×。

---

## §5 改动详细 — Spec docs

### 5.1 `tracker_implementation_notes.md §4.4`

**Before**:
> ### §4.4 S/G state-state IoU pair pre-filter（lock at 0.35）

**After** (改标题 + 加 omni_vis + best_yaw lock + 移动 location)：

> ### §4.4 Init / Goal pose quality filter（lock at phase-1）
> 
> 三层过滤，**全部 phase-1 (`precompute_state_graph.py`) 一次性做完**，task phase-2 直接读 filtered output：
> 
> 1. **`omni_vis ≥ 150`** (per position): drop dead-corner positions where omni-FOV weight too low
> 2. **`best_yaw_for_pos = argmax_y W_sums[(pos, y)]`**: each valid position contributes **1 state** at its most-informative yaw
> 3. **`state_iou ≤ 0.35`** (per pair, NPD-only): drop pairs where S/G FOV overlap too high

### 5.2 `tracker_implementation_notes.md §6.3` schema 段

`pair_candidates.json` schema 加 `valid_state_indices` 字段 + `config.omni_vis_threshold` + `stats.n_valid_positions / n_valid_states`。

### 5.3 `tracker_implementation_notes.md §9 杂项 lock`

加一条：
> - **Init / Goal quality**: 全部 phase-1 强制；agent runtime 不重新 filter

### 5.4 `tracker_demo_gen.md §B Preprocess 改造`

更新 pipeline 数据流 figure：
```
Phase 1 (shared, env-domain):
  Scene USD → walkable_grid/ → walkable_cells.json + walkable_grid.png
  → precompute_state_graph.py
    [state graph + per-state FOV + pairwise overlap + BFS + pair enumeration + state_iou]
    + omni_vis filter (≥ 150) + best_yaw selection (per valid pos) + valid_state_indices  ← NEW
  → visibility.json (全状态) + fov_cells.json (全状态) + pair_candidates.json (含 valid_state_indices, pairs filtered)
```

---

## §6 Validation 策略

### 6.1 CR bit-identical (BLOCKING gate)

**测试 1**: `kujiale_0035` 单 scene
```bash
cp /tmp/phaseBend/data/interioragent/kujiale_0035/camera_relocalization/pairs.json /tmp/cr_pairs_baseline.json
# Run new phase-1 + new phase-2
python precompute_state_graph.py --scene-dir /tmp/phaseBend/data/interioragent/kujiale_0035
python precompute_cr_difficulty.py --scene-dir /tmp/phaseBend/data/interioragent/kujiale_0035
# Diff
python -c "
import json
old = json.load(open('/tmp/cr_pairs_baseline.json'))
new = json.load(open('/tmp/phaseBend/data/interioragent/kujiale_0035/camera_relocalization/pairs.json'))
assert old['pairs'] == new['pairs'], 'CR pairs.json diff — refactor broke bit-identity'
print('CR bit-identical ✓')
"
```

如不 bit-identical → 排查 → 必要时 rollback。

**测试 2**: 全 13 scene CR aggregate stats (d1 d2 d3 跨 13 scene) 对照 Phase B-end 记录。

### 6.2 NPD threshold sweep (workflow)

```bash
# Phase 1 + CR phase 2 + NPD phase 2 全 13 scene rerun
bash assets/utils/generators/environmental/camera_relocalization/run_preprocess.sh /tmp/phaseBend/data
bash assets/utils/generators/environmental/novel_path_discovery/run_preprocess.sh /tmp/phaseBend/data

# Threshold sweep (mirror Phase D 用过的 sweep script)
python -c "<sweep code>"
```

User 看 sweep 结果 lock thresholds → 写进 `precompute_npd_demo.py::_TIER_T{1,2}` + `tracker_diff_metrics.md §C` + `build_validate_pipeline_npd.py::_TIER_T{1,2}`。

### 6.3 NPD HTML regenerate

```bash
# 重 build NPD HTML + sample renders + CR HTML
bash tests_jingwen/novel_path_discovery/run_render_validate_samples_npd.sh
python tests_jingwen/novel_path_discovery/build_validate_pipeline_npd.py ...
python tests_jingwen/camera_relocalization/build_validate_pipeline_html.py ...
```

### 6.4 Unit test 验证

`test_npd_parse.py` 全 24 case 应该不受影响。
`test_apply_forward_parity.py` 19 case 不受影响。

### 6.5 Cross-phase consistency re-sweep

Refactor 完跑一次 Explore-agent cross-phase audit — 重点 check：
- pair_candidates schema diff ↔ CR phase-2 read site / NPD phase-2 read site
- visibility.json schema unchanged → CR runtime `VisibilityData::score` 还工作
- fov_cells.json schema unchanged → NPD preprocess `_path_fov_union` 还工作

---

## §7 Risk + Mitigation

| Risk | Severity | Mitigation |
|---|---|---|
| CR pairs.json **非** bit-identical | HIGH | §6.1 测试 1 单 scene 验证；如失败 rollback |
| visibility.json runtime consumer 因 schema 变化崩 | MEDIUM | §2.4 设计明确 — visibility 不变 |
| NPD accept rate 大幅偏离（< 30% 或 > 70%） | MEDIUM | §4.3 monitor；如偏离 investigate |
| NPD tier 三等分破坏 | LOW | §6.2 re-sweep 解决；user 拍板 thresholds |
| Tracker doc 多处 spec drift | MEDIUM | §5 系列改动覆盖；grep "omni_vis\|best_yaw\|valid_state" 全扫 |

---

## §8 Workflow Timeline

| # | Step | Owner | Time | Blocking |
|---|---|---|---|---|
| 0 | **本 plan doc + tracker_implementation_notes spec update** | 我 | 30 min | — |
| 1 | **User review plan + lock-in** | user | 5 min | YES |
| 2 | Refactor phase-1 — add omni_vis/best_yaw/valid_state_indices | 我 | 1 hr | — |
| 3 | Simplify CR phase-2 — delete 30 lines, add valid_state_indices consumer | 我 | 30 min | — |
| 4 | Single-scene CR bit-identical verify | 我 | 15 min | YES (gate) |
| 5 | Full 13-scene rerun: phase-1 + CR phase-2 + NPD phase-2 | 我 | ~10 min wall | — |
| 6 | Aggregate CR stats diff vs Phase B-end baseline | 我 | 5 min | — |
| 7 | NPD tier threshold sweep + chat user lock | 我 + user | 10 min | YES (NPD viz) |
| 8 | Re-run NPD validate_pipeline rebuild | 我 | 5 min | — |
| 9 | Re-run CR validate_pipeline rebuild | 我 | 5 min | — |
| 10 | Update tracker audit log + cross-phase consistency sweep | 我 | 30 min | — |
| 11 | Post-implement check vs §9 checklist | 我 + user | 20 min | YES |
| **Total** | | | **~4 hr** | |

---

## §9 Post-implement Verification Checklist

- [ ] Phase-1: `pair_candidates.json` 含 `valid_state_indices` + `config.omni_vis_threshold` + `stats.n_valid_positions` 字段
- [ ] Phase-1: `visibility.json` / `fov_cells.json` states 集合 unchanged (4 yaws × open_pos)
- [ ] CR phase-2: `precompute_cr_difficulty.py` 不再含 `omni_vis` / `best_yaw_for_pos` / `valid_goal_positions` symbols
- [ ] CR `kujiale_0035` pairs.json **bit-identical** vs `/tmp/cr_pairs_baseline.json`
- [ ] CR 全 13 scene aggregate d1+d2+d3 跟 Phase B-end 记录的 ±0 diff
- [ ] NPD phase-2: code unchanged; pair pool 缩 ~13× (327K → ~25K)
- [ ] NPD accept rate ∈ [30%, 70%] (sanity)
- [ ] NPD tier thresholds lock (与 user 沟通 + 写进 3 处)
- [ ] NPD aggregate d1/d2/d3 三等分 (max gap < 5%)
- [ ] `tracker_implementation_notes.md §4.4 / §6.3 / §9` 全部更新
- [ ] `tracker_demo_gen.md §B Preprocess` 流图更新
- [ ] 两个 README 更新
- [ ] `test_npd_parse.py` 24/24 pass
- [ ] `test_apply_forward_parity.py` 19/19 pass
- [ ] Cross-phase audit (49+ PASS / 0 FAIL)
- [ ] `validate_pipeline_npd/index.html` 重生成 — sample renders 跟 user 期望
- [ ] `validate_pipeline/index.html` 重生成
- [ ] Tracker audit log 加 round-5 entry

---

## §10 Open Questions（要 user 拍板）

1. **NPD goal yaw 锁 best_yaw 还是 ANY yaw**?
   - 锁 best_yaw: demo 最后一帧 informative；pair pool 是 best × best
   - any yaw: NPD goal cell entry 任意 yaw 算成功 → 理论上 goal yaw 不影响 task，但 demo 最后一帧可能差
   - **建议**: 锁 best_yaw (跟 CR 对称、跟 init 对称、demo 完整度高)
   - User decision: ?

2. **Re-Gate Phase B-end USER GATE 0**?
   - 如果 CR bit-identical → 内部 refactor 不 re-gate
   - 如果 CR 有 diff → 该 re-gate
   - **建议**: 等 §6.1 验证结果，如 OK 不 re-gate
   - User decision: ?

3. **NPD tier threshold sweep 怎么 lock**?
   - 拿 sweep 结果跟 Phase D 一样给你 top candidates table，你拍板？
   - 或自动选 max-gap-min 直接 lock？
   - **建议**: 同 Phase D 给 table，user 拍板
   - User decision: ?
