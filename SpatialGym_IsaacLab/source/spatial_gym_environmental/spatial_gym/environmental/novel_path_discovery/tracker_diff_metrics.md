# Novel Path Discovery — Difficulty + Metrics（已 close）

> 跨 Round 4 brainstorm + senior meeting close。包含 §C difficulty bucketing 和 §A'' metrics scoring。
> 状态总览见 `tracker.md`；交互细节见 `tracker_interaction.md`；demo 算法见 `tracker_demo_gen.md`。

---

## §C — Difficulty Bucketing（F1 + fixed thresholds 13/15.5）

### 公式

```
d_score = L_demo × (1 + (1 − FOV_iou))
        = L_demo × (2 − FOV_iou)
```

其中：
- `L_demo` = demo path 长度（state-BFS step count，move + turn 之和）
- `FOV_iou` = `path_FOV(demo) ∩ path_FOV(corridor_orig_states) / ∪`（详见 `tracker_demo_gen.md`）

### 为什么是这个形式

| 部分 | 解释 |
|---|---|
| `L_demo` 不 rescale | 直接用原始步数；长 demo 本身就是更难（决策点多 + agent 要更长 plan）|
| `(1 + (1 − FOV_iou))` | range [1, 1.3]（因为 FOV ∈ [0.7, 1.0]，acceptance band 保证）。FOV 高 → 乘子 ≈ 1（不影响）；FOV 低 → 乘子最多 1.3，给"看不到 optimal" 的难 pair 加 30% 难度 bump |
| 整体 | length 主导（相对方差 2.3×），FOV 次要（相对方差 1.3×）。两者**非乘法主导**，length 决定 bucket，FOV 内排序 |

### Threshold（固定值，跨场景 stable）

```
d1: d_score < 13           (易)
d2: 13 ≤ d_score < 15.5    (中)
d3: d_score ≥ 15.5         (难)
```

**Calibration history**：
- v1 (Phase D pre-restructure，全 4-yaw pair pool, 327K pairs)：lock at 12.5/15.5，max gap 1.7%
- v2 (Phase D post-restructure, omni_vis + best_yaw at phase-1, ~13K pairs)：12.5/15.5 偏 d2（29.8/39.1/31.1, gap 5.8%）→ re-sweep → lock 13/15.5（35.0/33.9/31.1, gap **2.2%**）

### 实测分布（6 viz scene，6,623 ACCEPT pair；**v2 waypoint k=1**, 旧 12/15 thresholds, post 2026-05-14）

| bucket | n | % | L_demo range / mean | μ FOV |
|---|---|---|---|---|
| **d1** | 2,137 | **32.3%** | 9-11 (μ 9.8) | 0.913 |
| **d2** | 2,338 | **35.3%** | 10-14 (μ 12.1) | 0.897 |
| **d3** | 2,148 | **32.4%** | 12-21 (μ 15.4) | 0.881 |

→ 6 viz scene 上 12/15 已接近 33/33/33。

### 13 scene 全 test_subset 重测（327,843 ACCEPT pair；2026-05-15 Phase D）

13 scene shared phase-1 把 pair pool 从 CR-best-yaw subset 扩到全 reachable state pairs（多 ~8×），分布 shift；threshold sweep 显示 **12.5/15.5** 让 13 scene aggregate 落在 34/34/32 (max gap 1.7%)，因此 lock 改成 12.5/15.5。

| bucket | n | % | L_demo p25-p75 / μ |
|---|---|---|---|
| **d1** | 112,193 | **34.2%** | 9-11 (μ 10.3) |
| **d2** | 111,840 | **34.1%** | 12-14 (μ 12.5) |
| **d3** | 103,810 | **31.7%** | 14-17 (μ 15.7) |

> 旧 12/15 在 13 scene aggregate 上跑出 26/35/39 (max gap 12.7%)。详细 threshold sweep + L_demo per-bucket plot：`http://localhost:8889/jingwen/SpatialGym/logs/validate_pipeline_npd/index.html` (Phase D).

### v1 → v2 旋钮（v1 不动）

| 旋钮 | v1 | v2 候选 |
|---|---|---|
| `FOV_iou` 因子 | `(1 + (1-FOV))` | 也可以试 `1/FOV`、`exp(2·(1-FOV))` 等 |
| Length input | `L_demo` raw | 试 `L_opt` raw / `L_demo - L_opt` |
| Threshold | fixed 12.5 / 15.5 | quantile-based / scene-adaptive |
| Grid-IoU | not used | 加权融合（实验显示 grid 跟 FOV 部分相关，加 0.1 权重影响微小）|

---

## §A'' — Metrics Scoring

### 公式

```
score = success_indicator × path_efficiency × turn_efficiency
      = (1 if success else 0) × (L_opt / used_steps) × 1/(1 + α·(turn_count − 1))

with α = 0.05
```

### 各 sub-component

#### **success_indicator**：binary
- `True` iff agent 在 `max_episode_steps` 内进入 Goal cell
- `False` otherwise（超 budget 或永远没到）

#### **max_episode_steps**：
```
max_step = ⌈0.85 × L_demo⌉
```
- 相对 L_opt 的 slack：+2 ~ +6 步（看 L_opt 大小 + L_demo / L_opt 比例）
- L_demo > max_step（因为 0.85·demo < demo），所以**直接复刻 demo 必 fail** → 逼 agent 找 shortcut
- 详见 `tracker_implementation_notes.md` §4.1

#### **path_efficiency**：连续值，奖励短路径
```
path_eff = L_opt / used_steps  ∈ [0.67, 1.0]
```
- agent 走 optimal（used = L_opt）→ 1.0
- agent 用完 budget（used ≈ 1.275·L_opt）→ ≈ 0.78
- 1.5L_opt boundary（理论极限）→ 0.67

#### **turn_efficiency**：奖励 multi-action chaining
```
turn_eff = 1 / (1 + α·(turn_count − 1))   with α = 0.05
```
- turn=1（完美 chain 一发到位）→ **1.0** (满分)
- turn=2 → 0.95
- turn=5 → 0.83
- turn=10 → 0.69
- turn=18 (close to max) → 0.54

### α = 0.05 calibration（why）

| α | 1 turn | 2 | 5 | 10 | 18 |
|---|---|---|---|---|---|
| 0.03 (太松) | 1.00 | 0.97 | 0.89 | 0.78 | 0.66 |
| **0.05** ✅ | 1.00 | 0.95 | 0.83 | 0.69 | 0.54 |
| 0.075 | 1.00 | 0.93 | 0.77 | 0.60 | 0.44 |
| 0.1 (偏严) | 1.00 | 0.91 | 0.71 | 0.53 | 0.37 |

理由：
- "完美 agent"（1 turn full chain） → 满分 1.0 ✓
- "competent agent"（2-3 turn 简单切换）→ 0.91-0.95（小惩罚，合理）
- "保守 agent"（5-10 turn 每次 1-2 action）→ 0.69-0.83
- "差 agent"（每 turn 1 action，~max_step turns）→ 0.54
- spread 0.54-1.0，RL gradient 有信号

### Score range（举例 L_opt=8, max_step=⌈0.85·14⌉=12）

| 行为 | used | turn | path_eff | turn_eff | score |
|---|---|---|---|---|---|
| **Perfect agent**（走 optimal + 1 turn chain）| 8 | 1 | 1.00 | 1.00 | **1.00** |
| **Optimal path + 3 turn** | 8 | 3 | 1.00 | 0.91 | 0.91 |
| **Slightly suboptimal + 1 turn** (used=9) | 9 | 1 | 0.89 | 1.00 | 0.89 |
| **Mid + mid** (used=10, 5 turn) | 10 | 5 | 0.80 | 0.83 | 0.66 |
| **Barely succeed + slow** (used=12, 10 turn) | 12 | 10 | 0.67 | 0.69 | 0.46 |
| **Fail** | — | — | — | — | **0** |

### 历史决策（meeting notes）

- **Look removed** (2026-05-13 meeting)：原来用 look_count，现 senior 说去掉 look action，每 turn 渲染 image；改用 turn_count 替代 look_count（"用越少 turn 完成越好"）
- **0.05 vs 0.1**: 之前讨论过 α=0.1 偏严（5 turn 已经 0.71），改用 0.05 + 偏移公式（`1/(1+α·(turn−1))` 不是 `1/(1+α·turn)`），让 turn=1 时满分 1.0（"完美 chain" 应该满分）
- **Exponent form `path^(turn+1)` 弃**：optimal walk 时 1^anything=1 → look/turn 不扣分；non-optimal 时复合惩罚极快（极端）。乘法形式 path × turn_factor 更平滑

### v1 → v2 旋钮（v1 不动）

| 旋钮 | v1 | v2 候选 |
|---|---|---|
| `α` | 0.05 | E5 跑完 baseline 再 calibrate |
| max_step coef | 0.85 ceiling | 0.8 / 0.9 都试 |
| Composite form | 乘法 | 加权和 `w1·path + w2·turn` |
| `path_eff` formula | `L_opt / used` | linear `1 - (used-L_opt)/(budget-L_opt)` |

### 待跑实验

**E5**：random agent + GPT-5.4 baseline 的 turn_count + step_count 分布
- 用途：看 baseline 落在哪段（典型 turn 数 / 典型 path_eff），confirm α=0.05 reasonable
- 留到 Round 5 implementation 后跑
