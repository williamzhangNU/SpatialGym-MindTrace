# Demo Path Generation — 算法 close (v2: **Waypoint k=1**)

> 进度索引在 `tracker.md`。本文件锁定 §B 最终算法 + 配置 + 实验计划。
>
> **v2 update (2026-05-14 senior meeting)**：换算法到 **Waypoint k=1**。barrier 章节保留作历史 / 对比参考。

---

## v2 算法：Waypoint k=1

**核心思路**：不动 walkable，只**指定 1 个 off-corridor 中间点 w**，让 demo = `BFS(S→w) ++ BFS(w→G)`。比 barrier 接受率显著更高（49.7% vs 27%）且形状不强行 L-shape。

**Pipeline**（详细伪代码见 `tests_jingwen/novel_path_discovery/compare_methods.py: generate_demo_waypoint`）：

1. **Pre-filter（preprocess 阶段，§4.4）**：S/G state-state IoU > **0.35** 的 pair 直接 drop（lock at 0.35）
2. 算 `L_opt = BFS(S → G)`，`corridor_orig_cells` = union of all length=L_opt shortest paths
3. **反向 BFS from G**：得 `dist_G[s]` + `parent_to_G[s]`（加速：避免每个 candidate 单独 BFS(w→G)）
4. **候选 waypoint 池** = state set 满足：
   - `(x,y) ∉ corridor_orig_cells`（强制 off-corridor，否则路径退化）
   - `(x,y)` 不在 S 或 G 的 3×3 chebyshev ring（避免起终点附近退化）
   - `dist_S[w] + dist_G[w] ∈ [1.5·L_opt, 1.75·L_opt]`（控总长度）
5. seeded shuffle → 最多试 80 个 candidate w：
   - 重建 demo path = `reconstruct(S→w)` ++ `walk_via_parent(w→G)`
   - **形状约束**：cell-level self-avoid（不重复 grid cell）+ max consecutive forwards ≤ **3** + min turns ≥ **4**
   - **重叠约束**：grid-IoU(demo, corridor) ≤ 0.7 + FOV-IoU(demo_FOV, corridor_FOV) ≥ 0.7
6. 第一个全过 → ACCEPT；都 fail → ALL_TRIES_FAILED / FOV_LOW

**实验验证**（6 scene, full eligible pair pool, max-run=3）：

| metric | barrier (v1.2) | **waypoint k=1 (v2)** |
|---|---|---|
| accept rate | 27.0% | **49.7%** |
| ms per ACCEPT | 31.3 | **7.2** |
| ms per attempt | 8.5 | 3.6 |
| n keyframe (mean / range) | 9.8 / [7, 16] | 9.9 / [8, 16] |

更多对比（k=2 / cost-shape Dijkstra）见 `tests_jingwen/novel_path_discovery/compare_methods.py` + viz HTML。

### 为什么选 Waypoint k=1（不选 barrier / k=2 / cost-shape）

| 维度 | barrier | **k=1** ✅ | k=2 | cost-shape |
|---|---|---|---|---|
| accept rate | 27% | **49.7%** | 32% | 33% (+19% OVERSHOT) |
| ms / ACCEPT | 31.3 | **7.2** | 26.2 | 17.7 |
| 路径形状 | iterative L-shape | single L-bend | Z (双 bend) | smooth curve |
| 自然度 | OK | OK | 更绕但少见 | 最自然但最少 |

→ **k=1 速度 ~4× barrier + accept ~2×**；preprocess 10k+ pair 时差异显著。形状跟 barrier 接近，agent UX 不变。

### Visualization / 验证

- **4-way 对比 HTML**：`/home/user/jingwen/Data/novel_path_demo_compare/index.html`（同 (S,G) pair 上 4 method 输出 + 速度 / accept 表格）
- **Walkthrough（slide PPT 用）**：
  - barrier (历史): `/home/user/jingwen/Data/novel_path_demo_viz/walkthrough/`
  - k=2 (对比参考): `/home/user/jingwen/Data/novel_path_demo_viz/walkthrough_waypoint_k2/`
  - cost-shape (对比参考): `/home/user/jingwen/Data/novel_path_demo_viz/walkthrough_costshape/`
- **生成脚本**: `tests_jingwen/novel_path_discovery/compare_methods.py`, `walkthrough_*.py`

---

## v1.2 barrier 算法（历史 / 对比参考；**已弃用**）

walkable grid (0.25m) 上加虚拟 barrier（不真摆障碍物）让 BFS 绕道——渲染时场景不变，但 demo 视觉上 detour。算法 = **iterative cut**：每次切一个 barrier，BFS 看新长度，命中 `[1.5L, 1.75L]` 且 grid-IoU/FOV-IoU 都过即停。

## 关键定义

- **L_opt** = `bfs_state_step(S, G, walkable_original)`，**初始最优长度，永不变**
- **corridor_orig_cells** = ⋃ length=L_opt state-path 经过的 0.25m cells（**永不变；用作所有接受标准的 reference**）
- **corridor_orig_states** = 对应的 (x, y, yaw) state set（永不变；用作 corridor_FOV 计算）
- **cur_corridor** = 在当前 walkable_cur（已切前面 barriers）上的当前最优 state union（**每 round 重算，仅用于 barrier 选址**）
- **demo_cells** = 接受的 demo state-path 经过的 0.25m cells（state + transit）
- **grid-IoU** = `|demo_cells ∩ corridor_orig_cells| / |demo_cells ∪ corridor_orig_cells|`
- **path_FOV(P)** = `⋃_{s ∈ P} weighted_visible_cells(s).keys()`（binary 化，无 distance weight）
- **FOV-IoU** = `|path_FOV(demo) ∩ path_FOV(corridor_orig_states)| / |⋃|`
- **barrier_cells** = 以 b 为中心的 3×3 cell block ∩ walkable_cur

## 配置 (v1.2)

| 参数 | 值 | 注释 |
|---|---|---|
| `BARRIER_SIZE` | 3×3 | 0.75×0.75m；奇数边长 → 中心唯一 |
| `LEN_LO, LEN_HI` | 1.5, 1.75 | demo_L / L_opt 长度比 |
| `IOU_THETA` | 0.7 | grid-IoU 上限（demo vs **原始** corridor）|
| `FOV_IOU_LO` | 0.7 | FOV-IoU 下限（demo_FOV vs **原始** corridor_FOV）|
| `L_OPT_RANGE` | [6, 12] | 只 generate 这个 L_opt 区间的 pair |
| `MAX_BARRIERS` | 3 | iterative-cut 最多 stack 几层 |
| `MAX_TRIES_PER_ROUND` | 20 | 每轮试几个 candidate center |
| `MAX_PATH_TRIES` | 5 | **5 条 unique 路径**（dedup by tuple(state_path)，防止 shuffle 撞重复）|
| `MAX_PATH_DRAWS` | 20 (= 4× MAX_PATH_TRIES) | RNG 抽签上限（避免 narrow corridor 死循环）|
| **S/G exclusion zone** | chebyshev ≤ 1 | barrier center 不能在 S 或 G 周围 3×3 |

## 算法（pseudocode）

```python
def generate_demo(S, G, walkable, scene, scene_id, fov_cache):
    # ----- Stage 1: pair eligibility -----
    L_opt = bfs_state_step(S, G, walkable)
    if L_opt is None: return REJECT_DISCONNECTED_INIT
    if not (6 <= L_opt <= 12): return REJECT_OUT_OF_RANGE

    # ----- Stage 2: ORIGINAL corridor (FIXED, used for accept criteria) -----
    corridor_orig_cells, corridor_orig_states = compute_corridor(S, G, walkable, L_opt)
    corridor_fov_cells = None  # lazy

    # ----- Stage 3: iterative cut -----
    walkable_cur = walkable.copy()
    barriers = []
    cumulative_corridor = set(corridor_orig_cells)   # for viz only
    rng = seeded_rng(scene_id, S, G)

    def too_close_to_endpoints(b):  # exclude S, G, and their 3×3 ring
        return (chebyshev_dist(b, S) <= 1) or (chebyshev_dist(b, G) <= 1)

    for round in range(MAX_BARRIERS):
        L_cur, parent = bfs_state_step(S, G, walkable_cur)
        if L_cur is None: return REJECT_DISCONNECTED
        if L_cur > LEN_HI * L_opt: return REJECT_OVERSHOT

        # ----- Accept check (length OK? then multi-path retry with dedup) -----
        if LEN_LO * L_opt <= L_cur <= LEN_HI * L_opt:
            seen_paths = set()
            saw_grid_pass = False
            unique_tries = 0; draws = 0

            while unique_tries < MAX_PATH_TRIES and draws < MAX_PATH_DRAWS:
                draws += 1
                # First try uses already-computed parent; subsequent re-BFS with shuffled rng
                if unique_tries == 0:
                    demo_path = reconstruct_path(G, parent)
                else:
                    retry_rng = seeded_rng(scene_id, S, G, salt=draws)
                    _, p2 = bfs_state_step(S, G, walkable_cur, rng=retry_rng)
                    demo_path = reconstruct_path(G, p2)

                key = tuple(demo_path)
                if key in seen_paths: continue        # dedup: don't burn a try on duplicate
                seen_paths.add(key); unique_tries += 1

                demo_cells = path_cells_full(demo_path)
                grid_iou = iou(demo_cells, corridor_orig_cells)            # vs ORIGINAL
                if grid_iou > IOU_THETA: continue                          # try next path

                saw_grid_pass = True
                if corridor_fov_cells is None:
                    corridor_fov_cells = path_fov(corridor_orig_states, scene, fov_cache)
                demo_fov_cells = path_fov(demo_path, scene, fov_cache)
                fov_iou_v = iou(demo_fov_cells, corridor_fov_cells)        # vs ORIGINAL FOV

                if fov_iou_v >= FOV_IOU_LO:
                    return ACCEPT(L_opt, L_cur, grid_iou, fov_iou_v, barriers, demo_path)
                # else: FOV fail for this unique path; try another path (multi-optimal recovery)

            if saw_grid_pass:
                return REJECT_FOV_LOW       # ≥1 path passed grid but all failed FOV → terminal
            # else: all paths failed grid-IoU → fall through to add barrier (more cuts → lower IoU)

        # ----- Add barrier on CURRENT corridor (not original) -----
        cur_corridor_states = {s : d_S(s) + d_G(s) == L_cur in walkable_cur}
        cumulative_corridor |= state_pos_and_transit(cur_corridor_states)  # viz only

        cur_corridor_pos = {(s.x, s.y) for s in cur_corridor_states
                            if not too_close_to_endpoints((s.x, s.y))}
        if not cur_corridor_pos: return REJECT_NO_CANDIDATE

        candidates = shuffle(list(cur_corridor_pos), rng)
        for b in candidates[:MAX_TRIES_PER_ROUND]:
            cells = block_3x3(b) ∩ walkable_cur
            test_walkable = walkable_cur - cells
            new_L = bfs_state_step(S, G, test_walkable)
            if new_L is None: continue           # disconnects
            if new_L > LEN_HI * L_opt: continue  # overshoots
            walkable_cur = test_walkable
            barriers.append(cells)
            break
        else:
            return REJECT_ALL_TRIES_FAILED

    return REJECT_MAX_BARRIERS_EXHAUSTED
```

## Reject 类别（监控用）

| Code | 触发 | v1.2 处理 |
|---|---|---|
| `OUT_OF_RANGE` | L_opt ∉ [6, 12] | 跳过 (S, G) |
| `DISCONNECTED_INIT` | 原图 S, G 不连通（不应发生）| 直接 reject |
| `DISCONNECTED` | 上轮 barrier 切爆 | 直接 reject |
| `OVERSHOT` | L_cur > 1.75·L_opt | 直接 reject |
| `FOV_LOW` | 长度 + grid-IoU 都 OK，但 FOV-IoU < 0.7 | **terminal**，多 barrier 只会让 FOV 更低 |
| `NO_CANDIDATE` | 当前 corridor 经 S/G exclusion 过滤后为空 | 直接 reject |
| `ALL_TRIES_FAILED` | 一轮 20 个候选都 disconnect/overshoot | 直接 reject |
| `MAX_BARRIERS_EXHAUSTED` | 3 层 barrier 还没命中长度区间 | 直接 reject |

## v1.2 barrier 内部旋钮（仅供 barrier 内部 ablation 用，**不影响当前 v2 选型**）

| 旋钮 | v1.2 锁定值 | barrier 内部备选（已弃，仅参考）|
|---|---|---|
| `BARRIER_SIZE` | 3 固定 | random {2, 3, 4} or adaptive |
| Backtrack | 不 | overshoot 时回滚 last barrier 换 b |
| Demo 数 / pair | 1 | N（多 seed 多 demo） |
| BFS path tie-break | seeded random + dedup | 加权（preferred path style）|
| `IOU_THETA` | 0.7 固定 | 按 L_opt 分段（long path 用 0.55） |
| `FOV_IOU_LO` | 0.7（lock）| 按 L_opt 分段或更严 |

## Preprocess 改造（✅ closed 2026-05-14；详见 `tracker_implementation_notes.md` §6.3）

NPD preprocess pipeline 跟 CR 拆分 + 部分共享。**Pipeline 数据流**（高层）：

```
Phase 1 (shared, env-domain):
  Scene USD → walkable_grid/ → walkable_cells.json + walkable_grid.png
  → precompute_state_graph.py
    [state graph (pos × 4 yaws) + per-state FOV + pairwise overlap + BFS + pair enumeration + state_iou]
    + omni_vis ≥ 150 filter (per pos, drop dead corners)         ← shared quality filter (lock §4.4)
    + best_yaw_for_pos = argmax_y W_sums[(pos, y)] (per valid pos) ← shared quality filter
    + valid_state_indices  (best-yaw × valid pos subset)         ← emitted in pair_candidates.json
  → visibility.json (全 4-yaw states) + fov_cells.json (全 4-yaw states) +
    pair_candidates.json (states + valid_state_indices + pairs filtered to valid × valid)

Phase 2-NPD (task-specific, consume filtered output):
  → precompute_npd_demo.py (state_iou ≤ 0.35 filter + L_opt ∈ [6,12] filter + waypoint k=1 demo + F1 d_score + tier)
  → <scene>/novel_path_discovery/pairs.json (含 demo_path)

Phase 3-NPD:
  → generate_npd_manifest.py
  → manifest_npd_<dataset>.json
```

**重点**：
- Phase 1 是**两 task shared**（CR 也用，重构后），dump `pair_candidates.json` + `fov_cells.json` + 现有 `visibility.json`
- Phase 2 是 task-specific：CR 算 D-score + tier；NPD 算 demo path + state_iou + F1 + tier
- Per-pair demo path **preprocess dump**（不 runtime 算），写进 `<scene>/novel_path_discovery/pairs.json::pairs[i].demo_path`
- 跨 task **共享 param 命名**：`init / goal / L_opt / d_score / tier / fov_iou`（CR 把 `len` rename 成 `L_opt`）

详细 schema + 文件落位 + 共享 utils refactor 见 `tracker_implementation_notes.md` §5.2 + §6.3 + Q1-Q13 closed 表。

## 复杂度估算

每 (S, G) 主循环最多 `MAX_BARRIERS × MAX_TRIES_PER_ROUND = 60` 次 BFS。每次 BFS 在 ~1k cell scene 是毫秒级。**总耗时基本可忽略**，瓶颈是 FOV 计算（首次跑慢，cache 后秒级）。

## 当前 reject distribution（barrier v1.2, **历史参考**；6 viz scene 全部 12,896 eligible pair）

| Code | % | 含义 |
|---|---|---|
| **ACCEPT** | 27.1% | 全部 check 都过 |
| MAX_BARRIERS_EXHAUSTED | 60.5% | 加满 3 个 barrier 长度仍没落进 [1.5L, 1.75L]——常见于宽 corridor |
| ALL_TRIES_FAILED | 11.6% | 某 round 20 个候选 barrier 全 disconnect/overshoot |
| FOV_LOW | 0.9% | 长度 + grid-IoU 都过，但 FOV-IoU < 0.7（terminal）|
| OVERSHOT/DISCONNECTED/NO_CANDIDATE | 0% | 预检 candidate 阶段已过滤 |

### v2 Waypoint k=1 对比分布（同 6 scene，max-run=3）

| Code | barrier | **waypoint k=1** |
|---|---|---|
| ACCEPT | 27.0% | **49.7%** |
| ALL_TRIES_FAILED | — | 49.4% |
| FOV_LOW | 0.9% | 0.9% |
| MAX_BARRIERS_EXHAUSTED | 60.5% | n/a |

13 scene 全 test_subset 估算（v2 waypoint k=1 后）：
- L_opt ∈ [6, 12] 候选 ≈ **19,393** pair (45% of 42,902)
- **state_iou ≤ 0.35 pre-filter 后**：~10,054 pair (保留 51.8%, 见 `tracker_implementation_notes.md` §4.4)
- 进 waypoint k=1，~49.7% accept ≈ **~5,000** demo pair（量级跟 barrier ~5,200 同 order）

---

## ✅ Visualization 实验（已跑）

**Scene 选取**（2 per dataset, 6 total）：
- `interioragent/`: kujiale_0003, kujiale_0035
- `internscenes-gen/`: bedroom/12211, livingroom/6421
- `scenesmith/`: house/scene_047, room/scene_120

### v2 (waypoint k=1) HTML

- **4-way demo 算法对比**：http://localhost:8889/jingwen/Data/novel_path_demo_compare/index.html — same (S, G) pair 上 4 method 对比，含 timing + accept-rate 表格
- **Simulation 页面**：http://localhost:8889/jingwen/Data/novel_path_demo_viz/simulation.html — 3 scene 用 waypoint k=1 跑的真实 first-person keyframes (Isaac Lab quality 渲染) + system prompt + turn-0 user message
- **S/G FOV-IoU 分布 + threshold scan**：http://localhost:8889/jingwen/Data/sg_iou_analysis/index.html — distribution histogram + 9 个 threshold 的 drop/keep 比例 + 65 pair 的 S/G first-person 对比
- **Difficulty bucket 分布 (v2)**：http://localhost:8889/jingwen/Data/novel_path_demo_viz/difficulty.html — 用 waypoint k=1 demo 重跑的 d_score 分布（d1/d2/d3 = 32.6%/45.5%/21.9%）
- **PPT 用 walkthroughs**：
  - barrier (历史): `walkthrough/`
  - **waypoint k=2 (对比参考)**: `walkthrough_waypoint_k2/`
  - cost-shape (对比参考): `walkthrough_costshape/`

### v1.2 (barrier) HTML（历史参考）

- 主 HTML：http://localhost:8889/jingwen/Data/novel_path_demo_viz/index.html — 6 scene × 30 ACCEPT barrier overlay PNG

**脚本**：
- `tests_jingwen/novel_path_discovery/visualize_demo_paths.py` — barrier algorithm + main viz（v1.2 历史）
- `tests_jingwen/novel_path_discovery/compare_methods.py` — **v2 主算法** (`generate_demo_waypoint`) + 4-way 对比
- `tests_jingwen/novel_path_discovery/render_demo_simulation.py` — Isaac Lab 渲染（v2 用 waypoint k=1）
- `tests_jingwen/novel_path_discovery/build_simulation_html.py` — simulation 页拼接
- `tests_jingwen/novel_path_discovery/sg_iou_analysis.py` + `render_sg_iou_examples.py` — S/G state-state IoU 分析 + 65 pair 渲染
- `tests_jingwen/novel_path_discovery/build_difficulty_html.py` + `diff_F1_full_analysis.py` — difficulty bucket 分布
- `tests_jingwen/novel_path_discovery/walkthrough*.py` — PPT 用 step-by-step 可视化
- `tests_jingwen/novel_path_discovery/keyframe_stats.py` — 4 算法 keyframe 数（cap=3 合并后）per scene

**v2 结果**：waypoint k=1 demo accept 率 49.7%；FOV-IoU 全部 ≥ 0.7（acceptance band 保证）；keyframe count K mean=9.9，range [8, 16]。
