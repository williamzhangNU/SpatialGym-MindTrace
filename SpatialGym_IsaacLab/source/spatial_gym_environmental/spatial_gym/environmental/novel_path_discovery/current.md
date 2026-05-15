# Novel Path Discovery — Current Design Snapshot

> ⚠️ **Pre-v2 历史 snapshot（Round 3 meeting 前）**。下列内容**已被 Round 4 更新覆盖**，仅作早期设计思考的存档：
>   - 7-action set + `look_*` → **已删除**（v2 改回 4-action，无 look），见 `tracker_interaction.md`
>   - "budget = ⌊demo × 0.7⌋" → 改成 `⌈demo × 0.85⌉`（`tracker_implementation_notes.md` §4.1）
>   - 单 action per turn → 改成 **action sequence per turn**（`tracker_interaction.md` §3）
>   - barrier demo gen → v2 改 **Waypoint k=1**（`tracker_demo_gen.md`，post 2026-05-14）
>
> **当前 spec 请看 `tracker.md` + `tracker_*.md` 系列**。本文件保留只为回溯设计演化。
>
> 持续更新文件，记录设计现状、思考角度、考虑因素、与多备选方案的优劣。
> 给学长 meeting + 后续讨论参考用。
> 配套：`description.md` (senior 原 spec)、`discussion.md` (Round 1 + Round 2 brainstorm 历史)。

---

## 1. Task Spec 概要

### 1.1 两阶段流程

| 阶段 | 内容 | Agent 看到 |
|---|---|---|
| **Demo (passive)** | Oracle 沿 1.5–1.75× optimal 长度的次优路径走 S→G | 一次性给 ≤ 15 张第一人称 keyframe 图 + 文字 "this was the demo from S to G" |
| **Active** | Agent 在 S 出生（pose = demo 第一帧），自由探索找 shortcut | 每 step：current view + remaining budget；blocked 时给 "blocked" 提示 |

- **终止**：进入 G cell 时 oracle 自动 success；budget 耗尽 truncated → fail
- **关键**：**没有 `done` 动作**（这是唯一不需要 done 的 task；spec 设计精髓 —— 关掉 T6 image→pose 重定位的能力泄漏）

### 1.2 关键参数

| 参数 | 值 | 备注 |
|---|---|---|
| Walkable grid step | 0.25 m | 同 camera_reloc |
| Agent move step | 0.5 m (= 2 grid cells) | 同 camera_reloc，BFS 复用 |
| Demo length factor | 1.5–1.75 × optimal | confirmed by jingwen R3 |
| Active step budget | ⌊demo_len × 0.7⌋ basic moves | per spec |
| Keyframe 上限 | ≤ 15 | 实际 6–10 张就够 |

举例：optimal = 15 cells (basic moves)，demo = 22 cells (factor 1.47)，budget = ⌊22×0.7⌋ = 15。budget 等于 optimal → 任何非最优都失败，逼 agent 找真 shortcut。

---

## 2. Action Set（已 close 但保留多种 option 的优劣，meeting 可讨论）

### 2.1 当前方案：camera_reloc actions + look peek

```python
ACTIONS = (
    "move_forward",                          # multiplier ∈ [1, ...], 1 step / cell
    "turn_left", "turn_right", "turnaround", # 1 step, no movement
    "look_left", "look_right", "look_back",  # 0 step (FREE), no movement, render only
)
# 7 actions, NO `done`
```

- **`move_forward N`**: 沿当前 yaw 走 N 个 cell；撞墙 → 全段 revert + blocked feedback
- **`turn_*`**: 真实旋转 yaw（影响后续 move 方向），消耗 1 step
- **`look_*`**: peek-only（render at `yaw + offset`）；不动 state；**不消耗 step**

### 2.2 Look 的实现

`look` 不真转向，只给 agent 看一眼侧视图。设计意图：鼓励 agent 主动探查 survey 信息，但又不打乱真实导航 yaw。

实现方式：
- env 维护独立 `_step_count`（计 `move + turn`，**不计 look**）
- `_pre_physics_step` 检测 `look_*` → 临时设 `_temp_yaw_offset`，render 后下 step 复位
- override `_get_dones`: `truncated = (_step_count >= max_episode_steps)`，**不**用 DirectRLEnv 默认的 `episode_length_buf`

### 2.3 多备选 action set 的优劣（讨论用）

| 选项 | 描述 | 优 | 缺 |
|---|---|---|---|
| **A. (当前) camera_reloc + look** | turn + move_forward + look peek | BFS 与 camera_reloc 100% 共享；自然导航；look 鼓励 survey 探查 | look 实现稍多 plumbing（需 `_step_count` 解耦） |
| B. Senior NSWE 绝对 + look | move_n/s/e/w + look | 语义直观（"go north"），LLM 友好 | BFS 不能直接复用 camera_reloc；BFS 路径会出现"侧着走"（北→东→北）不自然 |
| C. 纯 camera_reloc actions（不加 look） | 完全复用 | 实现最简 | 失去 look peek 探查 survey 的设计；agent 必须 turn 才能看侧 → 浪费 budget |
| D. NSWE + 不加 look | senior spec 字面 | spec compliant | BFS 不复用 + 没 look 探查机制 |

> **决定**：选 A，原因 = BFS 复用 + look peek 平衡了 turn cost 与 survey 探查诉求。
> Meeting 议题：和学长 confirm A 是 OK 的；学长原 spec 写 NSWE 的考虑是什么。

---

## 3. Demo 路径生成算法（核心 brainstorm 议题）

### 3.1 共用前置：shortest-path corridor

**问题**：BFS 可能有多条 length=L 的最优路径；用单条 P\* 做"P\* ⊄ P_demo" 过严。

**解法**：定义 corridor = `{c : dist(S,c) + dist(c,G) == L}` —— 所有最优路径上的 cell 并集。一次 BFS reverse + 一次 forward (O(N)) 就枚举完。

用途：
1. **P\* ⊄ P_demo 严格条件** → "corridor 至少一个 cell 不在 demo"
2. **IoU 度量目标** → `IoU = |corridor ∩ visible_from_keyframes| / |corridor|`
3. **path_efficiency 指标** → optimal_len = L

### 3.2 4 种 demo 生成算法

#### 算法 A — Barrier-cell on shortest-path corridor ⭐ 推荐

```python
def gen_demo_barrier(S, G, walkable):
    L = bfs_dist(S, G)
    corridor = compute_corridor(S, G)
    interior = [c for c in corridor if c not in (S, G)]
    random.shuffle(interior)

    for barrier in interior:
        modified = walkable - {barrier}
        try:
            P_demo = bfs_path(S, G, modified)
        except NoPath:
            continue
        len_demo = len(P_demo) - 1
        if int(L * 1.5) <= len_demo <= int(L * 1.75):
            return P_demo, barrier   # P* ⊄ P_demo 自动满足
    return None
```

- ✅ 自然产出"绕道" demo，符合 Tolman 直觉
- ✅ P\* ⊄ P_demo **自动**保证（barrier 在 corridor 上但不在 bypass path 上）
- ✅ 1 BFS / barrier，速度快
- ✅ barrier 位置可调难度（近 S/G → 小绕道 / 中段 → 大绕道）
- ⚠ 单 barrier 长度可能不在 [1.5L, 1.75L]，要试多个
- ⚠ 极窄场景所有 barrier 失败 → fallback 到 B

#### 算法 B — Midpoint waypoint sampling (R2 提的方案)

```python
def gen_demo_waypoint(S, G, walkable, max_trials=50):
    L = bfs_dist(S, G)
    candidates = [c for c in walkable - corridor if min_dist_to_corridor(c) >= 2]

    for _ in range(max_trials):
        M = random.choice(candidates)
        L1, L2 = bfs_dist(S, M), bfs_dist(M, G)
        if int(L * 1.5) <= L1 + L2 <= int(L * 1.75):
            P_demo = bfs_path(S, M) + bfs_path(M, G)[1:]
            if any(c not in P_demo for c in corridor):
                return P_demo, M
    return None
```

- ✅ 直观；多样化（不同 M 不同 demo）
- ⚠ 随机命中，最坏 50 trials；不直接保证 P\* ⊄ P_demo（要后置 check）
- ⚠ M 太近 corridor → demo 像绕一小圈又回来，信息含量低
- ⚠ 当 (A) 失败时作 fallback

#### 算法 C — Detour insertion on P\*

```python
# 选 P* 上一段 [A..B]，替换为绕外侧的更长路径
for (i, j) in itertools.combinations(range(len(P_star)), 2):
    for X in walkable - corridor:
        new_demo = P_star[:i] + bfs_path(P_star[i], X) + bfs_path(X, P_star[j])[1:] + P_star[j+1:]
        if 1.5L <= len(new_demo)-1 <= 1.75L:
            return new_demo
```

- ✅ 最可控
- ⚠ Demo 看起来"像 P\* + 绕一段"，结构太规则不自然
- ⚠ 三层循环慢

#### 算法 D — K-shortest paths (Yen's)

```python
paths = yen_k_shortest(S, G, K=200)  # 长度排序
for P in paths:
    if 1.5L <= len(P)-1 <= 1.75L and not corridor ⊆ P:
        return P
```

- ✅ 完整枚举，最"好"的候选
- ⚠ Yen's O(K · N · (E + N log N))，K 要大才覆盖到 1.5L
- ⚠ 大场景慢（preprocess 跑数小时）

### 3.3 推荐：A 主 + B 兜底

A 主算法 → 80% pair 用它命中
A 失败 → B fallback（随机 midpoint 试 50 次）
都失败 → reject 该 (S, G) 不入 manifest

> Meeting 议题：算法选择 + 极端场景兜底策略

---

## 4. Difficulty Scoring（开放 brainstorm）

### 4.1 可纳入难度的维度

| 维度 | 含义 | 数据 |
|---|---|---|
| **A. demo 长度因子** | `len_demo / L` ∈ [1.5, 1.75] | demo |
| **B. 视觉 IoU** | `\|corridor ∩ visible_from_keyframes\| / \|corridor\|` | demo + walkable_grid FOV |
| **C. demo 转向次数** | num_turns | demo action seq |
| **D. 跨房间数** | demo 经过的 unique room_id 数 | demo + room_ids |
| **E. corridor 复杂度** | corridor cells / S-G 直线 ratio | corridor + 几何 |
| **F. barrier 离 S/G 距离** | `min(dist(barrier, S), dist(barrier, G))` | barrier-cell 算法时 |
| **G. shortcut 信息漏掉量** | corridor cells 不在任何 keyframe FOV 的数量 | = 1 - B |
| **H. 起点视野 → G** | S 第一帧 FOV 中 corridor 上的 cell 数 | start view + corridor |
| **I. landmark 显著度** | scene-level（每房间有特色 vs 走廊无差别） | scene metadata |
| **J. demo 第一动作 vs G 方向** | 第一步 yaw 与 (G-S) 向量夹角 | 几何 |

### 4.2 三种 bucketing 策略

#### 策略 1：单轴 IoU
- length filter (1.5–1.75) + IoU quantile 分档
- ✅ 简单可解释；ablation 方便
- ⚠ 同档 pair 其他维度差异大 → agent noisy

#### 策略 2：复合 score
- `D = α·(1-IoU) + β·length_factor + γ·turns + δ·rooms`
- ✅ 单值方便 sort
- ⚠ 权重 tune 黑箱、不可解释

#### 策略 3：IoU 主分档 + 多 facet 分析 ⭐ 推荐

- **主分档**：用 IoU 单轴（保留可解释性）
  - d1 (易): IoU ≥ Q66
  - d2 (中): Q33 ≤ IoU < Q66
  - d3 (难): Q0 ≤ IoU < Q33（含下限 0.5，更低则 reject）
- **每 pair 同时存所有 facet**（length factor / turns / rooms / barrier dist 等）
- HTML 报告里：每档内部按 facet 切分，看 success_rate 在 facet 维度的分布
- ✅ 主指标简单，二级分析丰富；不增加 runtime 复杂度
- ⚠ 文档 + 可视化更复杂

### 4.3 极端 case 处理

| 情况 | 处理 |
|---|---|
| IoU < 0.5（demo 几乎没覆盖 corridor） | **reject** 该 pair（信息不充分，不公平）。可选放 d4 单独分析 |
| IoU > 0.95（demo 几乎覆盖 corridor 全部） | 保留 → 归 d1（很易），用作"上限"对照 |
| Length factor 边缘（恰好 1.5 或 1.75） | 接受，bucket 内部 facet 分析时显示 |

> Meeting 议题：bucketing 策略选择 + 极端 case 阈值 + 是否加 facet 分析

---

## 5. Multiple-Optimal 处理（已 close）

引入 **shortest-path corridor** 概念（见 §3.1）。BFS reverse + forward 各一次 (O(N)) 即可枚举。

用途：
- P\* ⊄ P_demo 严格判定
- IoU 度量基准
- path_efficiency 分母

---

## 6. Observation 设计（已 close）

### 6.1 Demo 阶段（turn 0）

agent 收到的 conversation 第一条 user message：
```
你正在探索一个多房间室内环境。下面是一段从 S 到 G 的演示（passive demo，oracle 走的）：

Frame 1 (Start S):  [image]
Frame 2 (turn left into corridor):  [image]
Frame 3 (entered new room):  [image]
...
Frame K (Goal G):  [image]

接下来你将出生在 S，找一条更短的路径到 G。Step budget = B。
Actions:
  - move_forward [N]: 走 N 步（默认 1）
  - turn_left / turn_right / turnaround
  - look_left / look_right / look_back: 看一眼侧视图，不消耗 step

Current view: [image]
请输出第一个动作。
```

### 6.2 Active 阶段（turn ≥ 1）

简短 feedback：
```
Last action: <action>. Remaining budget: <B-i>.
Current view: [image]
```

如果上次 action 不可走（撞墙）：
```
Your last action <action> was blocked (wall). Remaining budget: <B-i>.
Current view: [image]
```

如果 parse 失败：复用 camera_reloc 的 fail prompt 模板。

如果 action 是 `look_*`：current view 显示 `yaw + offset` 视角；下 step 自动复位。

---

## 7. Keyframe 选择（已 close）

**单位 = action endpoint**（不是 cell-level）：

```
demo cell sequence:    [S, c1, c2, c3, c4, c5, c6, c7, c8, ..., G]
demo action sequence:  [move_forward 3, turn_left, move_forward 4, turn_right, move_forward 2, ...]
keyframes:             [拍 S, 拍 mf3 终点, 拍 turn_left 后, 拍 mf4 终点, 拍 turn_right 后, ...]
```

- 一个 `move_forward N` → 1 个 keyframe（在终点拍，朝当前 yaw）
- 一个 `turn_*` → 1 个 keyframe（转完后拍）
- 起始 S：1 个 keyframe；终点 G：1 个 keyframe

22-cell demo 通常产出 6–10 个 keyframe，远低于 ≤ 15 的 budget。

**待决定细节**（Meeting 可问）：
- 连续 `turn_left turn_left`（= turnaround）是否合并为 1 frame？
- 长 `move_forward N` (N > 5) 是否插中间 frame？

---

## 8. 评估指标（待精化定义）

Per spec：

| 指标 | 当前定义 | 待 confirm |
|---|---|---|
| **F1 success_rate** | 入 G cell 算成功 | ✅ |
| **F2 path_efficiency** | `optimal_len / actual_path_len`（仅成功 episode） | ✅ |
| **F3 novelty_score** | `1 − Jaccard(agent_cells, demo_cells)` | ⚠ demo_cells 是 keyframe cells 还是整个 demo 路径 cells？建议用整个 demo（更宽松） |
| **F4 route_fallback_rate** | agent 走过的连续 cell 子序列在 demo 里的占比 | ⚠ 算法定义？最长公共子串 / agent_len？还是 max(子序列匹配) / agent_len？ |
| **F5 性能 × 可见性曲线** | 在 d1/d2/d3 分别报 success_rate | ⚠ x 轴是 IoU 数值还是 d1/d2/d3 离散？ |

> Meeting 议题：F3 / F4 / F5 精化定义

---

## 9. Preprocessing 共享设计（重要 — Round 3 by jingwen）

**关键 insight**：scene preprocess 是离线跑 + 上传 HuggingFace，**不是每个 task 各跑一次**。所以应该一次跑出两个 task 的 metadata。

### 9.1 拆分 `precompute_difficulty.py`

当前一个文件包含：
1. BFS（reverse + path reconstruct）— 通用
2. Pair 枚举（init, goal × 4 yaws）— 通用
3. D-score（FOV 加权 visibility AUC）— **camera_reloc 专属**
4. visibility.json 输出（pairwise FOV-IOU 表）— **camera_reloc 专属**

### 9.2 拆分提议

```
walkable_grid/                                            # 已有
  bfs.py             # NEW: reverse_bfs, reconstruct_path, enumerate_pairs
  corridor.py        # NEW: shortest-path corridor 计算
  fov.py             # 已有：weighted_visible_cells
  ...

camera_relocalization/precompute_camera_reloc.py          # rename + 瘦身
  imports: walkable_grid.bfs / fov
  outputs: difficulty_scores.json (D-score) + visibility.json (pairwise)

novel_path_discovery/precompute_novel_path.py             # NEW
  imports: walkable_grid.bfs / corridor / fov
  outputs: novel_path_pairs.json (含 demo, keyframes, IoU, difficulty_tier)

assets/utils/generators/environmental/run_preprocess.sh
  → 跑 walkable_grid 计算（共用）
  → 跑两 task 的 precompute*.py
```

### 9.3 Manifest entry 示例

```json
{
  "id": "scene_xxx",
  "usd": "...",
  "dataset_type": "interioragent",
  "walkable_cells": "walkable_cells.json",
  "difficulty_scores": "difficulty_scores.json",
  "visibility": "visibility.json",
  "novel_path_pairs": "novel_path_pairs.json",
  "difficulty_counts": {"d1": 5, "d2": 8, "d3": 3},
  "novel_path_difficulty_counts": {"d1": 7, "d2": 5, "d3": 4}
}
```

camera_reloc env 读 `difficulty_scores` + `visibility` 字段；novel_path env 读 `novel_path_pairs` + `novel_path_difficulty_counts`。互不干扰。

### 9.4 时机

- 拆分涉及改 camera_reloc PR-bound 路径 → 需要 ping 学长授权
- Meeting 议题：refactor 跟 novel_path PR 一起做，还是单独发 refactor PR 优先 merge？
- 若一起：novel_path PR 体量更大，review 周期长
- 若单独：refactor PR 先 merge → novel_path PR 基于干净 base

---

## 10. 文件结构提议

参考 camera_relocalization 的结构（一致性 + 易维护）：

```
source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/
  __init__.py                            # gym register
  novel_path_discovery_env.py            # Env + VLMEnv
  novel_path_discovery_env_cfg.py        # SceneCfg + EnvCfg + VLMEnvCfg
  novel_path_discovery_metrics.py        # success_rate, path_efficiency, novelty, route_fallback
  constants.py                           # ACTIONS, ACT_IDX, FORWARD_DX/DY, YAW_ANGLES, DIFFICULTY_*
  navigation_utils.py                    # 复用 + 新增 demo_generation, corridor 计算
  scene_utils.py                         # WalkableData, lighting (轻量版，不需要 VisibilityData)
  README.md
  description.md       # senior 原 spec
  discussion.md        # Round 1+2 brainstorm
  current.md           # 本文件

assets/utils/generators/environmental/novel_path_discovery/
  precompute_novel_path.py               # 主 preprocess
  generate_novel_path_manifest.py        # manifest 生成
  README.md

tests_jingwen/
  camera_relocalization/                 # 已有的迁移到这里
    run_camera_reloc_*.sh
    test_apply_forward_parity.py
    validate_*.py
    visualize_iou_spectrum.py
  novel_path_discovery/                  # 新增
    run_novel_path_*.sh
    test_demo_generation_parity.py       # barrier-cell 算法 vs reference Python impl
    test_corridor_parity.py              # corridor 计算 vs reference
    validate_novel_path.py               # preprocess 验证
    visualize_demo_paths.py              # demo / corridor / keyframes overlay PNG
  shared/                                # 跨 task 通用
    run_gpt54_eval.sh, run_gemini_eval.sh   # 用 --task 参数
```

---

## 11. 仍待 brainstorm / Meeting 议题清单

| # | 议题 | 当前思路 |
|---|---|---|
| 1 | Action set: A 方案（cam_reloc + look）OK？还是 senior 偏好 NSWE？ | 倾向 A，BFS 共用 |
| 2 | Demo 生成算法：A barrier-cell 主 + B midpoint 兜底 OK？ | 倾向这组合 |
| 3 | 难度 bucketing：策略 3（IoU 主轴 + facet 分析） | 倾向，但要确认 IoU lower bound |
| 4 | 难度极端 case：IoU < 0.5 reject？ | 倾向 reject |
| 5 | Preprocessing 拆分时机：novel_path PR 一起 vs 单独 refactor PR | 倾向单独 refactor 先 merge，干净 |
| 6 | F3 novelty_score 的 demo_cells 定义：keyframe cells vs 整个 demo path cells | 倾向整个 demo path（更宽松） |
| 7 | F4 route_fallback_rate 算法：最长公共子串 / agent_len？ | 待 confirm |
| 8 | Look 在 prompt 里如何描述？是否给 agent 提示"用 look 探查侧面"？ | 倾向给 hint，鼓励 active 探查 survey |
| 9 | Demo prompt 措辞：要不要明确说"demo 是 suboptimal、找 shorter path"？ | 倾向明确说，节省 agent 推理 token |
| 10 | Walkable grid step 是否调整（仍 0.5m）？ | 仍 0.5m，与 cam_reloc 一致 |

---

## 12. 实施时间线（粗）

```
T+0      Round 3 brainstorm 收尾（current.md + meeting 讨论）
T+0~1    Round 4：implementation 细节（env hooks / metrics / preprocess pipeline）
T+1~3    实现：env + metrics + constants + navigation_utils + scene_utils
T+3~5    实现：preprocess + manifest + visualization
T+5~6    Tests: parity test (barrier-cell, corridor) + smoke + validate
T+6~7    Eval: GPT-5.4 + Gemini end-to-end 对照 baseline
T+7~8    PR sync to jingwen-clean + force-push
T+8+     学长 review iteration
```

(单位是天；具体看 PR feedback 节奏)

---

## 13. 与 camera_relocalization 的复用关系（细节）

| 模块 | 复用程度 | 说明 |
|---|---|---|
| `core/utils/rotation.py` | 100% | euler_xyz_to_quat, look_at_quat 等通用 |
| `walkable_grid/` (assets) | 100% + 扩展 | 加 bfs.py + corridor.py |
| `apply_forward_tensor` | 100% | 直接 import |
| `build_adjacency_tensor` | 100% | 直接 import |
| `WalkableData` | 100% | 直接 import 或复制 dataclass |
| `VisibilityData` | 0% | novel_path 不需要 pairwise FOV-IOU 表 |
| `_write_camera_poses` | 100% | 复制相同实现到 novel_path env |
| `precompute_difficulty.py` BFS 部分 | 提到 walkable_grid/bfs.py 共用 | 拆分 refactor |
| `precompute_difficulty.py` D-score 部分 | 0% | camera_reloc 专属 |
| `configure_lighting` | 100% | 直接 import 或复制 |
| `ACT_IDX, ACTION_RE, YAW_ANGLES, FORWARD_DX/DY` | 100% | 直接 import 或在 novel_path 的 constants.py 重复定义 |
| Action set tuple | 部分 | move + turn 复用，加 look |
| Metrics base (avg_num_actions / done_rate / efficiency) | 80% | done_rate 不适用（无 done action）；其他通用 |

---

> 文件最后更新：Round 3 brainstorm 中。Round 4（implementation 细节）开始前再统一更新一次。
