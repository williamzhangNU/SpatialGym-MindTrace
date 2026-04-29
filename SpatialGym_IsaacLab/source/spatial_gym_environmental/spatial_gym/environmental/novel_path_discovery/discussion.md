# Novel Path Discovery — 设计讨论

> 本文档记录 Claude 与 jingwen 在实现前的设计讨论。Round 1 是初次过完 senior skeleton + camera_reloc 后列出的所有讨论点；Round 2 是 jingwen 把 Round 1 放进本文件后，Claude 进一步具体化的核心算法 + 新冒出来的设计点。等 jingwen feedback 后进入 Round 3 一起 close 各项分歧。

---

## Round 1 — 讨论提纲

把 senior 的 skeleton + description 和 camera_reloc 整个看完了，也对照了 figural 那边怎么组织的。下面列我认为需要讨论的所有点，分模块写，每个点带目前的想法 / 几条 fork，但先不下结论 —— 一项一项过。

### 0. 现状速览（信息对齐用）

Senior 的 skeleton（`source/.../novel_path_discovery/`）：

- `description.txt` —— T7 的认知框架 + 评估指标 + senior 在末尾的口语版 idea
- 3 个骨架文件总共 133 行，全是 `TODO: ...` 占位（`grid_size=10`、`max_episode_steps=50`、action_set 是 `forward/backward/left/right`）
- 没有 `assets/generators/.../novel_path_discovery/` 目录

关键 spec 点（来自 description）：

- 两阶段：passive demo (1.5×–2.5× optimal) + active (budget = ⌊demo × 0.7⌋)
- S 和 G 在两阶段共享（demo 的第一帧 = S，最后一帧 = G）
- Auto-terminate 进入 G cell；无 submit / done 动作；不告诉 agent "是否到了"
- Action：`move(N/S/E/W)` 一格 + `look(L/R/back)` 原地旋转、不消耗步数
- Keyframe 在决策点采样（转向、跨房间、过地标），≤ 15 帧
- 场景约束：`P* ⊄ P_demo`（最优路径至少一格在 demo 外）+ demo 对 shortcut 的可见性要够高

Camera_reloc 可直接 reuse 的（约 60%）：

- `apply_forward_tensor`、`build_adjacency_tensor`、`_write_camera_poses`
- `WalkableData` / `load_walkable_data` / `configure_lighting`
- `walkable_grid/` 整个 submodule（`grid.py` / `geometry.py` / `fov.py` / `dataset_*.py`）
- BFS + path reconstruction（`precompute_difficulty.py` 里的 `_reverse_bfs` / `_reconstruct_path`）
- Constants: `YAW_ANGLES` / `FORWARD_DX,DY` / `DIR_MAP` / `ACTIONS` / `ACT_IDX` / `ACTION_RE`
- `BaseTaskMetrics` 的 `avg_num_actions` / `avg_cost` / `done_rate` / `avg_efficiency`

Camera_reloc 不能 reuse、需要 novel_path 自己写的：

- D-score（基于 FOV 的 difficulty 评分） — novel_path 需要自己的难度度量
- `visibility.json`（pairwise FOV-IOU 表）
- `_extract_images` + `format_observation` + `get_system_prompt`（任务语义不同）
- `_get_dones` 的判定逻辑（auto-terminate vs submit-done）
- Demo 阶段整套机制（完全 novel —— 任何 task 都没有 passive playback）

### A. Task 语义层面（应该比较快 close 的）

- **A1**：demo 长度 — senior 口语版说 "1.5"，description 说 "1.5×–2.5×"。建议哪种？
  - 想法：取 1.5× 作为 d1，区间 [1.5, 2.5] 作为难度档（d1=1.5×, d2=2.0×, d3=2.5×）—— 难度越大 demo 越绕路、信息越冗余
- **A2**：active budget — `⌊demo × 0.7⌋`，等价于 ≈ 优化路径的 1.05×–1.75×，对应难度 d1 是 1.05×（极紧）、d3 是 1.75×（宽松）。要不要重新校准一下，或者就按 description 走？
- **A3**：S/G 在 demo 和 active 共享 —— 确认。这意味着 active 第一帧的 pose 必须严格等于 demo 第一帧。
- **A4**：要不要保留 "submit_done"？description 明确说不要（auto-terminate at G cell），相当于关掉 T6 的 image→pose 通道。同意 senior 的理由。
- **A5**：失败时给 agent 的反馈是什么？走错就直接 budget 耗尽 truncated，无中途信号？还是 active 阶段每步告诉 agent "你离 G 还有多远 / 还剩几步"？
  - 倾向不给 "到 G 的距离"（那等于明示 G 位置），但可以给剩余 budget（这是 fairness 的一部分）。

### B. ⭐ Passive demo 的算法设计（senior 主要要 brainstorm 的）

这是核心难点。要在一条 1.5× 长度的次优路径上选 ≤ 15 张 keyframe，让 agent 能推断 shortcut 但不直接看到它。

- **B1: demo 路径生成**
  - 选项 1：BFS 找最优 → 在最优路径上"插绕路"（detour insertion），保证 P* ⊂ P_demo（违反 spec！）
  - 选项 2：BFS 找最优 → 选一条总长 1.5× 的单调远离再回来的次优路径（保证 P* ⊄ P_demo，强制至少一格 shortcut 在 demo 外）—— 倾向这个
  - 选项 3：在 G 周围画"逆向 envelope"：选一些必须经过的 region，让 demo 绕道但路过这些 region —— 更可控但更复杂
  - 关键约束：demo 至少 1 个 cell 不在最优路径上（否则就是 P\* ⊂ P_demo）+ 最优路径中的 cells 大多数被 demo 路径"看到过"（视野范围内即算可见）

- **B2: keyframe 选择**
  - description 说"决策点"：转向 / 跨房间 / 过地标
  - 实现思路：沿 demo 走过的 cell 序列，在以下事件触发 keyframe —
    - (i) 朝向变化（到这一格 yaw 与上一格不同）
    - (ii) 跨房间（room_id 变化，camera_reloc 已经有 room_ids）
    - (iii) FOV 内出现"新地标"（以前 N 帧没见过的高显著性物体或新房间） —— 这个需要 visibility / saliency 计算
  - 预算 ≤ 15 帧，多了就优先级排序后取 top-15（朝向变化 + 跨房间 > FOV 新内容）
  - 要不要先实现 (i)+(ii) 简化版，先跑通再加 (iii)？

- **B3: keyframe 渲染时的 pose**
  - 沿 demo 走的过程中，每一步 yaw 怎么定？三个选项：
    - 永远朝下一格的方向（最自然，最像走路）
    - 每个 cell 让 agent 朝最远端 G 方向（demo 是 omniscient teacher）
    - 沿 demo 路径的"动作序列"决定 yaw（move N/S/E/W 决定朝向，跨房间时插一帧 look-around）
  - 倾向第 1 个 + 跨房间时插一帧 360° look-around（4 个 yaw 都拍） —— 但 keyframe 数会爆炸，需要限制

- **B4: shortcut 信息充分性的可计算 metric**
  - description 说 "可见性比例由实现选择，并作为难度档暴露给评估端"
  - 一种实现：optimal 路径的 N_opt 个 cell 中，被 demo 路径上某 cell 的 FOV 看到（用现有 `weighted_visible_cells`）的比例
  - 这个数值就是 `shortcut_visibility_ratio ∈ [0,1]`，作为难度筛选 / 分档的依据
  - 需要预先 reject 那些 ratio < 阈值的 (S, G) 对

### C. 难度系统（替代 D-score）

可调节维度（description 列了 5 个）：

- 环境大小（grid cells 数）
- 最优比（demo / optimal 的倍数）
- shortcut visibility ratio
- 地标密度
- 动态障碍（先不考虑？）

怎么压成 d1/d2/d3？两种思路：

- 思路 1：单轴分档 —— 只用 visibility ratio 分（高=简单 / 低=难），其他维度作为筛选
- 思路 2：复合 score —— 类似 camera_reloc 的 D-score，混合 grid_size × optimal_ratio × (1−visibility) 之类

倾向思路 1（单轴清晰，研究分析容易）+ grid_size 当作场景属性而非难度档。

### D. 动作空间：cardinal 还是 yaw-relative？

这是和 camera_reloc 一个不同的关键设计点：

- description 说：`move(N/S/E/W)` 绝对方向 + `look(L/R/back)` 不消耗步数
- camera_reloc：`move_forward(n)` 相对当前 yaw + `turn_left/right/around`

影响：

- 如果 N/S/E/W 绝对：每一步消耗 1 grid，旋转免费 → 朝向只是为了"看"
- 如果保留 camera_reloc 那套：朝向决定移动方向，turn 也是动作（虽然成本不同）

倾向遵循 senior 的 spec（cardinal），理由：

- look 不消耗步数 → 鼓励 agent 主动 "环顾"，符合 survey knowledge 主题
- 动作语义对 LLM 更直白（"go north" vs "turn left then forward"）
- kinematics 复用：`apply_forward_tensor` 的语义是"一格、绝对方向"，直接 reuse 无障碍 —— 只是 yaw 不再决定方向，而由 action 类型决定（move N → use FORWARD_DX/DY[0]、move E → [1]、...）

但是：camera_reloc 的 `ACT_IDX` / `ACTION_RE` 等 reuse 不动；只是 `ACTIONS` 集合换成 `(move_n, move_s, move_e, move_w, look_left, look_right, look_back)`。

### E. Observation 设计

- Active 阶段每步给 agent 看什么？
  - 最简：只看 current view（当前位置 + 当前 yaw 渲染图）
  - 中等：current view + demo keyframe 序列（每步都 replay 全部 demo）
  - 完整：current view + demo + remaining budget + step counter
- Demo 第一次给 agent 时怎么呈现？
  - 一次性给 ≤ 15 张图 + 文字 "this was the demo from S to G"
  - 还是分多步增量给？

倾向：初始一次性给完 demo，之后每步只看 current view（避免 context 爆炸 + 强制 agent 真的"记住"survey）+ 给 remaining budget。

### F. 评估指标

description 列的 5 个指标都很清楚，主要确认实现：

- **F1**：`success_rate`（auto-terminate 触发就算成功）
- **F2**：`path_efficiency = optimal_len / actual_len`（仅成功 episode）
- **F3**：`novelty_score = 1 − Jaccard(agent_cells, demo_cells)`（最关键 —— 验证不是死记）
- **F4**：`route_fallback_rate` —— 算法定义？建议：agent 走过的连续 cell 子序列在 demo 里出现的比例（最长公共子串 / agent 总长度），高 = 死记 demo
- **F5**：`performance × visibility curve` —— 在 d1/d2/d3 分别报 success_rate

### G. 数据预处理（`assets/utils/generators/.../novel_path_discovery/`）

需要在已有 `walkable_grid/` 之上新加：

- **`precompute_novel_path.py`**（替代 `precompute_difficulty.py`）：
  - 枚举 (S, G) 对（用现有 BFS reuse）
  - 对每对 (S, G)：BFS 找 optimal P*；生成候选 demo 路径（B1 的算法）；过滤 P\* ⊄ P_demo；计算 `shortcut_visibility_ratio`；按 ratio 分档
  - 输出 `novel_path_pairs.json`（每个 pair 包含 S, G, optimal_path, demo_path, demo_keyframes (cell+yaw)、shortcut_visibility, difficulty_tier）
- **manifest schema 扩展**：`difficulty_counts: {"d1": ..., "d2": ..., "d3": ...}` 同 camera_reloc，但 d 含义不同
- **可视化**（可选但有用）：`render_demo_paths.py` —— 输出每个 (S,G) 的 optimal vs demo overlay PNG，方便人眼检查 demo 质量

### H. 代码组织（可复用部分往哪搬？）

camera_reloc 把 `apply_forward_tensor` / `build_adjacency_tensor` 放在 `navigation_utils.py` 里。novel_path 要复用，三个选项：

- **(a)** 留在 camera_reloc，novel_path `from spatial_gym.environmental.camera_relocalization.navigation_utils import ...` —— **不行**，task 之间不应该互相 import（破坏独立性，figural 也没人这么干）
- **(b)** 复制一份到 novel_path —— **不行**，违反 DRY，且 parity test 会过不了一致性
- **(c)** ⭐ 把这些 walkable-nav 通用 helper 提到 `core/utils/walkable_nav.py`（或 `core/utils/navigation.py`），两个 task 都从 core 来
  - 同时把 `walkable_grid/` submodule 从 `assets/utils/generators/environmental/camera_relocalization/walkable_grid/` 提到 `assets/utils/generators/core/walkable_grid/` 或 `assets/utils/walkable_grid/`
  - 但这要改 camera_reloc 的 import，是个新的 PR（不能塞进 novel_path PR 里）
  - 学长之前授权的 core 改动只有 `rotation.py`，再加这个需要 ping 学长

倾向 (c) + 先单独发一个"refactor PR：lift walkable_nav helpers to core"，等学长 review 通过后再发 novel_path PR。这个顺序需要和 user 确认。

如果嫌 PR 太碎可以：(c-bis) novel_path 暂时复制 `apply_forward_tensor` 到自己的 `navigation_utils.py`，配 parity test 保证一致；等以后再 lift。但代码 hygiene 不如直接 (c)。

### I. tests_jingwen 重组

当前 flat：`run_camera_reloc_*.sh`、`test_apply_forward_parity.py`、`validate_*.py`、`render_*.py`、`diag_*.py` 都堆一起。

提议：

```
tests_jingwen/
  shared/                  # 跨任务通用
    run_gpt54_eval.sh, run_gemini_eval.sh   # 任意 task 都能用，model 是参数
  camera_relocalization/
    run_camera_reloc_vlm_test.sh
    test_apply_forward_parity.py
    validate_preprocess.py, validate_build_html.py
    render_*.py, diag_*.py    # 全是 camera_reloc 数据集相关
  novel_path_discovery/      # 这次新建
    run_novel_path_test.sh
    test_demo_generation.py    # demo path generator parity / sanity
    validate_novel_path_preprocess.py
    visualize_demo_paths.py
```

`run_gpt54_eval.sh` / `run_gemini_eval.sh` 已经是参数化的（`--task`），适合 `shared/`。

### 建议的讨论顺序

逻辑依赖：先定 task 语义 → 再定算法 → 再定数据预处理 → 最后讨论代码组织。建议顺序：

1. A 系列（task 语义快速 close）+ D（动作空间）
2. B 系列（passive demo 算法 —— 核心讨论）
3. E（observation）+ F（评估指标）
4. C（难度档）
5. G（预处理 pipeline 草案）
6. H（代码组织 —— 决定要不要先发 refactor PR）+ I（test 目录）

---

## Round 2 — 把 Round 1 含糊的几个点想得更具体

重新过了一遍 description.md + Round 1 之后，把当时含糊的几个点想得更具体了，记一下新增的思考。

### 1. B1 demo 路径生成算法 —— 具体到伪代码

之前提了 3 个 option 没下结论。仔细想了下，**主选 midpoint waypoint sampling**，detour-insertion 作 fallback：

```python
def generate_demo_path(S, G, walkable, adjacency, factor=1.5, tol=0.1, max_trials=50):
    P_star = bfs_path(S, G)            # optimal
    L = len(P_star) - 1                 # edges count
    L_min, L_max = int(L*(factor-tol)), int(L*(factor+tol))
    P_star_set = set(P_star)

    # Primary: pick a midpoint M off-route, demo = BFS(S→M) + BFS(M→G)
    for _ in range(max_trials):
        M = sample_walkable_cell(min_dist_to_P_star=max(2, L//4))
        L1, L2 = bfs_dist(S, M), bfs_dist(M, G)
        if not (L_min <= L1 + L2 <= L_max): continue
        P_demo = bfs_path(S, M) + bfs_path(M, G)[1:]
        if G in P_demo[1:-1]: continue           # G must only end the path
        if P_star_set <= set(P_demo): continue   # P* ⊄ P_demo (spec)
        return P_demo

    # Fallback: replace a contiguous segment of P* with an off-route detour
    return insert_detour(P_star, walkable, adjacency, target_L=int(L*factor))
```

**关键参数 `min_dist_to_P_star`**：M 离最优路径太近 → demo 几乎重合 P*；太远 → length 超 1.5L。`max(2, L//4)` 是经验起点。

**Detour-insertion** 用作兜底（窄场景没有合适 M）：随机选 P* 上的一段 [A..B]，替换成 A → X → B 经过某个 off-route X 的更长路径。最坏情况若 fallback 也失败，报告"该 (S,G) 对在当前难度下不可行"，preprocess 跳过。

### 2. B2 keyframe 选择 —— Round 1 框架不对

Round 1 想用"决策点"（turn / room change / FOV new content）打分。**重新想了下其实不对** —— keyframe 选择的目标应该是**最大化对 P\* 的覆盖**，因为这才直接决定 agent 能不能推断 shortcut。决策点只是 tiebreaker。

预处理时 P* 已知，用 **greedy max-cover**：

```python
def select_keyframes(P_demo, yaw_demo, P_star, fov_per_cell, budget=15):
    P_star_set = set(P_star)
    chosen = {0, len(P_demo)-1}                  # always S and G
    covered = (fov_per_cell[0] | fov_per_cell[-1]) & P_star_set

    while len(chosen) < budget:
        best_i, best_gain = -1, 0
        for i in range(1, len(P_demo)-1):
            if i in chosen: continue
            gain = len((fov_per_cell[i] & P_star_set) - covered)
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_gain == 0: break                 # marginal coverage exhausted
        chosen.add(best_i)
        covered |= fov_per_cell[best_i] & P_star_set

    # If budget left, fill with decision-point tiebreaker (turns, room changes)
    if len(chosen) < budget:
        chosen |= top_k_decision_points(P_demo, yaw_demo, k=budget-len(chosen))

    return sorted(chosen)
```

**这是合法用 P\***：preprocessor 是 omniscient，可以"挑"显示哪些 view 给 agent，使 agent **理论上能推出** P\*。Agent 自己看不到 P\*。

### 3. B4 visibility ratio —— 必须从 keyframes 算，不是 demo 全程

这点 Round 1 想错了。Agent 实际看到的只有 ≤ 15 张 keyframe 图，不是 demo 走过的所有 cell。所以：

```
shortcut_visibility = |P* ∩ (∪ FOV(cell, yaw) for (cell, yaw) in keyframes)| / |P*|
```

这把 B2 和 B4 耦合了：keyframe 选得好 → vis 高，反之 vis 低。难度档**直接来自 vis 这个数**，不需要再 mix 别的维度。

### 4. B3 yaw —— 简化

每个 keyframe cell 的 yaw = **方向 of motion 朝下一格**（最自然，符合"走路"模型）。例外：

- 起点 S 的 yaw = 朝 P_demo[1] 方向
- 终点 G 的 yaw = 朝 P_demo[-2] 方向（或者另选 goal yaw）
- 不在 keyframe 转角处插额外 360° look-around（budget 紧）

如果 keyframe 不够覆盖 → 是 B1 demo 路径设计的问题（重新生成），不是用更多 yaw 弥补的问题。

### 5. 移动是否 auto-orient yaw？（Round 1 没明确）

两种模型：

- **A. 独立**：`move N` 只改 pos，yaw 保持。agent 用 `look_*` 主动转向。
- **B. Auto-orient**（倾向）：`move N` → pos += (0,1) **同时** yaw = 北。`look_*` 独立改 yaw 不动 pos。

倾向 B 因为：

- 与 demo rendering convention 一致（demo 每帧都 face direction-of-motion）
- agent 移动后立刻能"看到前方"，符合直觉
- look_back 语义自然（"我刚 move N 现在 look back" = 看自己来路）
- LLM 用绝对方向，"go north" 紧跟"look east" 比"go north (still facing west) then look ahead" 清晰得多

### 6. Demo replay 还是只在 turn 0 给一次？（Round 1 略带过）

倾向**只在 turn 0 给**（不每 turn replay）。理由：

- Spec 强调"survey 整合 vs 路线记忆"，replay 等于送分，agent 不需整合
- LLM long context → 历史 conversation 里 demo 还在，agent 可重新关注
- Token budget 考虑：每 turn replay 15 张图 × 15 turn = 225 张图

### 7. Length factor 是不是难度轴？（Round 1 想错了）

description 说 "1.5×–2.5×" 但同时也列了 visibility 作难度。两者哪个真正驱动难度？

新想法：**fix length factor 在 1.5×（±0.1 tol），用 visibility ratio 作唯一难度轴**。理由：

- 单轴 difficulty 干净，ablation 容易解释
- 高 length factor 意味更多 keyframe coverage 候选，反而可能更简单（不一定难）
- visibility 直接量"shortcut info supply"，最直接

难度档（quantile-based 阈值待真实数据 fit）：

| 档 | vis_ratio |
|---|---|
| d1 (易) | ≥ 0.85 |
| d2 (中) | [0.70, 0.85) |
| d3 (难) | [0.55, 0.70) |
| reject | < 0.55（demo 太弱，公平性问题） |

### 8. Step budget = ⌊demo_len × 0.7⌋（Round 1 没仔细想）

demo 1.5× × 0.7 = optimal × 1.05。也就是 d1 budget 比 optimal 多 5%。**很紧**。预期效果：

- 走 demo 路 → 1.5× 远超 budget 1.05× → 必失败
- 走 optimal → 刚好够 5% 的余量
- 走 任何介于的路 → 风险

这是**关键 incentive**：必须找接近 optimal 的 shortcut，别死记 demo。比 description 严但也是它说的。

### 9. Demo 渲染机制：live vs precomputed（Round 1 没考虑）

每次 reset 渲 15 张 keyframe = 15 × render_warmup ≈ 120 sim frames，比 camera_reloc 的 2 pass 慢 ~7×。

两种实现：

- **A. Live**（与 camera_reloc 同模式）：`_reset_idx` 里循环 set camera pose + render + capture
- **B. Precomputed**：preprocessing 阶段离线渲好 PNG/JPG，runtime 直接 `load_image`

倾向 **A live**，因为：

- 一致性：与 agent runtime view 同 shader/lighting
- 实现简单（复用 camera_reloc 的 render flow）
- ~4s/reset 在 eval 里可接受

如果将来 K 大要做 GRPO 训练再考虑 precompute。

### 10. Action set + ACT_IDX 具体定义（Round 1 模糊）

```python
ACTIONS = (
    "move_n", "move_s", "move_e", "move_w",
    "look_left", "look_right", "look_back",
)
ACT_IDX = make_act_idx(ACTIONS)  # {"move_n": 0, ..., "look_back": 6}

# Move-action → (dx, dy)
MOVE_DELTAS = torch.tensor([
    [0,  1],   # N: +y
    [0, -1],   # S: -y
    [1,  0],   # E: +x
    [-1, 0],   # W: -x
])

# Move-action → resulting yaw_idx (auto-orient on move)
# camera_reloc convention: yaw 0=+x, 1=+y, 2=-x, 3=-y
MOVE_TO_YAW = torch.tensor([1, 3, 0, 2])   # N, S, E, W

# Look-action → yaw delta (in 90° units, mod 4)
LOOK_YAW_DELTAS = torch.tensor([1, -1, 2])  # left=+90 CCW, right=-90 CW, back=+180
```

跟 camera_reloc 区别：

- camera_reloc 是"yaw-relative move forward + turn"
- novel_path 是"absolute cardinal move + free look"
- `apply_forward_tensor` 仍然能 reuse —— novel_path 调用时把 yaw_idx 替换成 `MOVE_TO_YAW[move_action_idx]`，再 multiplier=1，就等价

### 11. 边界 case 整理

- **Blocked move**：撞墙，pos 不变，但**计入 budget**（防 stall + 公平惩罚）。反馈"Your move N was blocked (wall)."
- **Demo 路径重复 cell**：允许（不强制 simple path），但不能经过 G 中途
- **Agent 中途进 G**：立即 terminated success，即使 budget 还剩
- **Budget 耗尽且 agent 在 G**：terminated 优先于 truncated，算 success
- **Multiple optimal paths**：BFS 任选一条，success 标准只看是否到 G + budget 内，不要求走具体的 P*

### 12. Preprocessing 输出 schema 草案

每个 (S, G) pair 一条记录：

```json
{
  "S": [ix, iy, yaw_idx],
  "G": [ix, iy, yaw_idx],
  "optimal_path": [[ix, iy], ...],
  "demo_path": [[ix, iy], ...],
  "demo_yaws": [yaw_idx, ...],
  "keyframe_indices": [int, ...],     // 索引到 demo_path
  "shortcut_visibility": float,
  "difficulty_tier": int,             // 1/2/3
  "optimal_length": int,
  "demo_length": int,
  "step_budget": int                  // ⌊demo_length × 0.7⌋
}
```

输出文件：`novel_path_pairs.json`，每个 scene 一份，runtime 加载到 per-variation 数据结构里。

---

## Round 2 余下的开放疑问 / 想听 jingwen 的

| # | 问题 | Claude 倾向 | 拿不准的点 |
|---|---|---|---|
| 1 | move 是否 auto-orient yaw? | 是 (Round 2 §5) | agent 想"侧着走"看 landmark 时变成 2 步操作 |
| 2 | demo replay 还是只 turn 0 一次? | 只 turn 0 (Round 2 §6) | 短上下文模型会忘 |
| 3 | length factor 是不是难度轴? | 不是，固定 1.5× (Round 2 §7) | description 把它列了，学长可能预期它是 |
| 4 | shortcut_vis 是 cell-level 用 `weighted_visible_cells`? | 是 (Round 2 §3) | "走廊级" / "拓扑级" 在小 grid 下区分不清 |
| 5 | demo 渲染 live 还是 precompute? | live (Round 2 §9) | preprocess 重，但 K 小时无所谓 |
| 6 | Blocked move 是否计入 budget? | 是 (Round 2 §11) | 也可以选不计 + 显式 "wall" 反馈 |
| 7 | demo 路径允许重复 cell 吗（不含 G）? | 允许 (Round 2 §11) | simple path 限制太死 |
| 8 | Approach A 失败 → detour-insertion fallback；都失败 → preprocess 跳过 | 是 (Round 2 §1) | 数据集利用率取决于 fallback 成功率 |
| 9 | C 难度档阈值 [0.85 / 0.70 / 0.55] | 经验起点 (Round 2 §7) | 真实 vis 分布可能让某档没数据 |
| 10 | F4 route_fallback_rate 精确定义 | 最长公共子串/agent_len | 也可以 # subseq matches 或 hamming-style |
| 11 | H 代码组织：先发 refactor PR 还是 novel_path 先复制 | refactor PR 先 (Round 1 §H) | 学长还在 update main，时机问题 |

等 jingwen feedback。
