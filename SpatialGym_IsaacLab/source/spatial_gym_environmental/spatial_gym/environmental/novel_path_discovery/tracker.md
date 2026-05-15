# Novel Path Discovery — 实施 Tracker

> **进度索引**。每一类设计 close 后，详细内容搬到独立的 `tracker_<topic>.md`；本文件只留进度 + 还未 close 的 open items + workflow。
>
> 配套：`description.md` (senior 原 spec)、`discussion.md` (R1+R2 早期 brainstorm)、`current.md` (R3 meeting 前的 snapshot)。

---

## ✅ 已 close（详见对应 md）

| 主题 | 详细文件 | 一句话 |
|---|---|---|
| **Interaction & Action Scheme** (v2) | [`tracker_interaction.md`](./tracker_interaction.md) | **4 个 nav action**（no look, no done）；action sequence per turn；blocked / Goal entry 截断（Goal 只比 position）；每 turn 渲染最终 pose；prompt + feedback 模板；keyframe cap=3 |
| **Demo Path Generation** (v2 — **Waypoint k=1**, post 2026-05-14 senior meeting) | [`tracker_demo_gen.md`](./tracker_demo_gen.md) | pick 1 off-corridor waypoint w；demo = BFS(S→w) ++ BFS(w→G)；accept iff `L_demo∈[1.5L,1.75L]` 且 `grid-IoU ≤ 0.7` 且 `FOV-IoU ≥ 0.7` 且 cell-level self-avoid 且 max-run≤3 直走 且 min-turns≥4。**S/G state-state IoU pre-filter at 0.35**（`tracker_implementation_notes.md` §4.4）。4-way 对比验证 waypoint k=1 接受率/速度最高（49.7% / 7.2ms per ACCEPT，max-run=3）。Barrier / k=2 / cost-shape 见 viz HTML。|
| **Difficulty + Metrics** | [`tracker_diff_metrics.md`](./tracker_diff_metrics.md) | **Difficulty**: F1 `d_score = L_demo × (1 + (1 − FOV_iou))`，fixed thresholds **12 / 15** → d1/d2/d3 ≈ 32/35/32%（v2 waypoint k=1 数据，接近 3 等分）。**Metrics**: `score = success × (L_opt / used_steps) × 1/(1 + 0.05·(turn-1))`；max_step = ⌈0.85·demo_len⌉ |

> 实现层面的卡点 → 见 [`tracker_implementation_notes.md`](./tracker_implementation_notes.md)，留到 Round 5。

---

## ⏳ Round 5 Implementation — 全部规划见 `tracker_implementation_notes.md`

> Task spec 已全 close。Round 5 **所有 implementation-level** 内容（references / 原则 / 框架契约 / CR PR lesson / locked items / 复用 plan / 文件 layout / 决议状态 / workflow）都在 [`tracker_implementation_notes.md`](./tracker_implementation_notes.md)（重组 2026-05-14；后续讨论结果都 update 在那里）。本节只留 TOC 指引：

| Section | 内容 |
|---|---|
| §0 | 必读 reference 列表（doc / CLAUDE.md / PR review / template）|
| §1 | Locked 原则（code quality / file length / PR 红线 / naming / cfg boundary / action set）|
| §2 | 框架集成契约（State API / VLM API / Orchestrator / Metrics）|
| §3 | CR PR review lesson（templates / constants / dividers / reuse）|
| §4 | Locked 实施细节（step + turn budget / goal entry / sequence lifecycle / state_iou 0.35 / max_turns 25）|
| §5 | 复用 plan（core / camera_reloc refactor scope / figural 模式）|
| §6 | 文件 layout：NPD 目录 + `environmental/{constants.py, utils/}` shared layer + preprocess restructure schema |
| §7 | NPD vs figural 差异（implementation 注意点）|
| §8 | **Open decisions Q1-Q13** — 全部 closed（含 Q6 2026-05-15 read base API 后 lock）|
| §9 | 杂项（state buffer 命名 / FD-MC 等）|
| §10 | 实施 workflow — §10.0 工作纪律 + §10.1 phase 顺序（A→H, 含 2 个 USER GATE）+ Mirror priority 表 |

→ **当前状态**：✅ Phase A + B + B-end **done**（2026-05-15）；USER GATE 0 cleared；§8 决议全 closed；§10 重组为 8 phase (A→H) + 3 个 USER GATE（B-end / E / F）。Q6 / Open-2 / Open-3 全部 closed in §4.3/§4.6/§4.7。**下一步：Phase C — NPD env 重写（rewrite skeleton）**。早期 G1-G7 讨论快照已删除；如需历史回溯请看 git log 或 `current.md`。

---

## 📊 Pending experiments

| # | 实验 | 输出 | 用途 |
|---|---|---|---|
| **E5** | baseline (random / GPT-5.4) 的 turn-count + step-count 分布 | 直方图 | 看 α=0.05 turn penalty 是否合理；calibrate ratio 范围 |

E5 留到 Round 5 implementation 后跑（要先 implement env + 跑 baseline）。

---

## 📋 后续讨论顺序

```
✅ Round 4.1   Interaction & Action Scheme v1            — DONE
✅ Round 4.2   Demo Path Generation v1.2 (barrier)        — DONE (historical) → tracker_demo_gen.md
✅ Round 4.3   Difficulty + Metrics                       — DONE → tracker_diff_metrics.md
✅ Round 4.4   Senior meeting：remove look，互动 reframe v2  — DONE → tracker_interaction.md v2
✅ Round 4.5   Demo gen v2 — 4-way 比较 + lock Waypoint k=1 (post 2026-05-14 senior meeting) → tracker_demo_gen.md
✅ Round 5.A  Phase A — shared env layer refactor（CR import 改 shared，apply_forward_tensor 扩展 check_goal） → DONE 2026-05-15
✅ Round 5.B  Phase B — preprocess restructure（拆 shared phase-1 + CR phase-2，schema rename `len→L_opt`, `difficulty_scores→pairs`） → DONE 2026-05-15
✅ Round 5.B-end  Phase B-end — CR full pipeline + GPT-5.4 eval + 2 viz HTML → USER GATE 0 CLEARED 2026-05-15
[现在] Round 5.C  Phase C — NPD env 重写（rewrite skeleton 用 state-API + 接 shared layer）
```

---

## 📎 与 camera_reloc 的复用关系（post Q2/Q3/Q4/Q5 决议）

**共享代码** —— 从 `camera_relocalization/` 抽到 `environmental/` root（详 `tracker_implementation_notes.md` §5.2 + §6.2）：
- `environmental/constants.py`：`PoseState`, `YAW_ANGLES`, `FORWARD_DX/DY`, `ACTION_HELP_TEMPLATE`
- `environmental/utils/navigation.py`：`apply_forward_tensor`（扩展加 `check_goal=False`）+ `build_adjacency_tensor`
- `environmental/utils/scene.py`：`WalkableData` / `VisibilityData` / `load_*` / `configure_lighting`

**Preprocess artifact 复用**（详 `tracker_implementation_notes.md` §6.3）：
- `walkable_cells.json` / `visibility.json` / `fov_cells.json` (NEW, preprocess-only) / `pair_candidates.json` (NEW, shared phase-1)
- 每 task 自己 phase-2 输出 `<scene>/<task>/pairs.json`（CR rename `difficulty_scores.json` → `pairs.json`，`len` 字段 → `L_opt`）

**camera_reloc 专属（不 reuse，留 CR-task-dir）**:
- D-score / tier 计算公式
- `ACTIONS` 含 `done`、对应的 `ACT_IDX` / `ACTION_RE` / `DIFFICULTY_MAX_STEPS` / `DIFFICULTY_CONSTRAINTS`
- `sample_pair_for_tier` (CR sampling strategy)

**NPD 全新**:
- Demo phase 机制（任何 task 都没有 passive playback）
- Corridor 计算（state-step shortest path 并集）
- Waypoint k=1 demo 生成算法
- S/G state-state IoU pre-filter at 0.35（preprocess 阶段）
- F1 difficulty `L_demo × (1 + (1-FOV_iou))` + 12/15 thresholds
- **Action sequence per turn**（每 turn 多动作；blocked 截断 + Goal entry 终止）⭐ 与所有现有 task 都不同
- turn-count penalty in metrics
- max_step per-pair `⌈0.85·L_demo⌉`（随 episode 变化）
