# Pending Tasks — 未完成 / 需重写

> 这几个 task 都还要写 env 主体。跑通后按 [visualizations.md](visualizations.md) 放示例。

---

## 1. SpatialRelation — env 重写 (@zhuangzhe)

### 核心问题

旧 action 是 `place(obj, cell)` —— 用 **坐标** 表达放置，goal 却用 **关系** 表达。两者 modality 不一致 → C2 forward probe 退化：agent 只要记住"我刚说了 D5"就能预测，不需要关系推理。这破坏了与 MR / PT（action 与 goal 同 modality）的结构对齐。

### 设计原则（**硬约束**）

**Action 与 goal 必须同 modality**。其他都是实现细节，可自由设计。

### 可能方向（不是 spec — 自己拍）

- **方向 A — 关系型 action**：`move(target, relation, anchor)`，与 goal 同在 relation 空间。
  - 直接关系（N/S/E/W、邻接、距离、between）→ 单步对应
  - 链式关系（`closer_to` / `farther_from` / 群体序数 / 距离比较）→ 没有单步 action，强迫多步增量 + 跨物体推理
  - relation snap 到 cell；目标格被占就 fail → 顺序规划压力
- **方向 B — 完全重设计 task**：如果想到 action-goal modality 对齐的更好实现（甚至换核心 mechanic），完全可以。决策理由写到 design doc。

不论哪个方向，**goal 生成必须满足**：
- 至少 1 条链式型约束（否则模型走"约束一对一 map action"的捷径）
- 至少 1 对冲突约束（强迫重规划 + anchor 排序）
- 初始全部违反（防局部修补）

### 新增评估指标

- **Action-type entropy**：action 类别分布的熵；过低 → goal 设计退化为单类旁路
- **Derived-relation accuracy**：FD C2 probe 的直接读数（一步 action 后，target 与剩余 N-1 物体的关系）

### 任务清单

**Phase 1 — Design**
- [ ] 写 design doc（方向选择 + 理由 + action vocab 草表）→ [visualizations.md](visualizations.md)
- [ ] **Design doc 写完先和 @pingyue 对一遍**（modality / action vocab / 评估指标都过过）再进 Phase 2

**Phase 2 — Implementation**
- [ ] 重写 env / cfg / `parse_action` / `sample_random_action`
- [ ] 按 [state-api-refactor.md](state-api-refactor.md) 一次到位新 API（不要先写旧 API 再迁移）

**Phase 3 — Debug + smoke**
- [ ] 刷新 [tasks/spatial-relation.md](tasks/spatial-relation.md) checklist
- [ ] 跑 random agent smoke：truncation、parse-fail、action-failed、`done` 判定都正确
- [ ] 放 random-agent run report + success / failure 图 → [visualizations.md](visualizations.md)

**Phase 4 — FD-MC 接入**
- [ ] 注册 `SpatialGym-SpatialRelation-FD-MC-v0` + 三件套
- [ ] 跑 [dynamics/debugging-recipes.md](dynamics/debugging-recipes.md) recipe #1 / #3 / #10 / #11

---

## 2. NovelPathDiscovery — 实现 (@jingwen)

> `novel_path_discovery_env.py` / `_env_cfg.py` 共 6 个 TODO；env 主体写完后 FD-MC + state API 可一次到位。

### 任务清单

**Phase 1 — Implementation**
- [x] grid walls / agent prim spawn
- [x] TiledCamera 接入（顶视 / 第一人称按你的设计选）
- [x] **`step_states`**：移动 + collision 判定 + 返回 `info["action_failed"]`；不要重写 `_pre_physics_step` —— [base_env.py](../source/spatial_gym_core/spatial_gym/core/base_env.py) 已经把 `step_states → commit_states → render` 串好了
- [x] `_get_observations`：image + 必要的 text 字段（visited mask 等）
- [x] `_reset_idx`：随机 start-goal pair + per-variation seed
- [x] `_get_rewards`：跟其他 task 一致返回 `zeros`（目前 MR / AC / PT / CR / SR 都是 0 reward，VLM 不靠 RL 信号；reward shaping 列为 future TODO）
- [x] gym register `SpatialGym-NovelPathDiscovery-v0`
- [x] 按 [state-api-refactor.md](state-api-refactor.md) 直接走新 API

**Phase 2 — Debug + smoke**
- [x] 在 `tasks/` 下新建 `novel-path-discovery.md`（参考 MR 格式：通用静态检查 + smoke + 边界）
- [x] 跑 random agent smoke：truncation、parse-fail、action-failed、reset 重 roll 都正确
- [x] 放 random-agent run report + success / failure 图 → [visualizations.md](visualizations.md)

**Phase 3 — FD-MC 接入**
- [ ] 注册 `SpatialGym-NovelPathDiscovery-FD-MC-v0` + 三件套
- [ ] 跑 [dynamics/debugging-recipes.md](dynamics/debugging-recipes.md) recipe #1 / #3 / #10 / #11

---

## 3. Mental Folding — 新 task (@zhuangzhe)

> 类比 mental rotation，但操作的是 2D 展开图 → 3D 折叠。先写 design doc 把范围 / action 词表定清楚再开实现。

- [ ] Design doc：展开图来源（CLEVR-like / 程序生成）、折叠 action 词表、goal 表示、评估指标
- [ ] env 主体实现 + `parse_action` + gym register（按新 state API）
- [ ] smoke + 示例 → [visualizations.md](visualizations.md)
- [ ] FD-MC 接入：注册 `SpatialGym-MentalFolding-FD-MC-v0`、跑 recipe #1 / #3 / #10 / #11
