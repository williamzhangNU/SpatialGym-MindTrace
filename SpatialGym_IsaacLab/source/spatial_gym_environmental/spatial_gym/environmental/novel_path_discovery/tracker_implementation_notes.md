# Novel Path Discovery — Implementation Notes

> 这里收集 **implementation-level** 的设计决定 / 卡点 / 复用计划 / 文件组织 / open questions。
> 任务级 setting（interaction / demo gen / metrics）已 close，见 `tracker.md` + `tracker_*.md` 系列。
> 本文件是 Round 5 开干前的总参考；改代码前请逐节核对，**遇任何不确定先回到这里和聊天讨论，不要自行判断**。

---

## §0. 必读 reference（implementation 前逐项过一遍）

| 类别 | 路径 | 重点 |
|---|---|---|
| 总约束 | `/home/user/jingwen/SpatialGym/.claude/CLAUDE.md` | Code Standards / Naming / K×B / Don'ts 全部硬约束 |
| 进度 + 索引 | `tracker.md` (同目录) | 当前进度 + Round 5 章节 TOC |
| 交互 spec (v2) | `tracker_interaction.md` (同目录) | action sequence、feedback 模板、step/turn counting、prompt |
| Demo 算法 (v2) | `tracker_demo_gen.md` (同目录) | Waypoint k=1 算法 + pre-filter at 0.35 |
| 难度 + 指标 | `tracker_diff_metrics.md` (同目录) | F1 + 12/15 bucket、score 公式 |
| 框架文档 | `doc/state-api-refactor.md` | `step_states / set_states / get_states / commit_states` 契约 + `StateNode` 默认 to/from_tensors |
| 框架文档 | `doc/README.md` | 5 task 状态 + NPD 标记 skeleton |
| 框架文档 | `doc/tasks/README.md` | 通用 task checklist（NOOP guard, parse fallback, smoke 命令）|
| 框架文档 | `doc/tasks/camera-relocalization.md` | CR 的 smoke 检查清单（模板用） |
| 框架文档 | `doc/assets.md §4` | CR preprocess pipeline + manifest schema |
| CR PR review | `camera_relocalization/pr_review_3.txt` | **必读**严苛 review 标准（红线 + alignment + clean） |
| CR PR review | `camera_relocalization/pr_review_3_feedback.txt` | 学长第三轮反馈结论 |
| CR PR review | `camera_relocalization/pr_comment_3.txt`、`pr_comment_4.txt`、`pr_comments_1.txt`、`pr_comments_2.txt` | 历史 review 的具体点 |
| CR sync 影响 | `camera_relocalization/main_branch_update_impact.md` | 学长 main-branch refactor 对 CR 的具体改动（state-API / VLM base / metrics 通道 / FD-MC graph） |

**Templates**（实现 NPD 时严格对照）：
- `source/spatial_gym_figural/.../mental_rotation/` — 学长亲手写的最新模板（**最权威**）
- `source/spatial_gym_environmental/.../camera_relocalization/` — post-sync 已 align mental_rotation；NPD 跟它最近

---

## §1. Locked 原则（hard constraints — 不讨论）

### §1.1 Code quality

- **简洁、短、清晰** — 一个文件做一件事；不要"以防万一"的抽象；不要 dead code；不要超前设计
- **modular over monolithic** — 跨 task 可复用的放 `spatial_gym_core/`；env-level 共享放 environmental shared 层（详 §6）；task 特有的留 task 目录
- **type annotations 全签名都有** —— `Any` 仅在不可避免时（如异构 trajectory dict 字段）
- **docstring** —— Google style；trivial 一行；public API 全写 Args/Returns/Raises
- **No magic numbers** —— 配置进 `*EnvCfg` 或 `constants.py`；prompt 模板用 `{step}` 等占位符填入
- **Torch-first** —— per-env 操作必须 batched tensor，禁止 `for i in range(N)` Python 循环（mask / `torch.where` / `gather`）。Python loop 只允许在低频路径（reset、preprocess）
- **No `Any`-typed dict 传值** —— 用 `@dataclass` 显式结构（CLAUDE.md "Coding Preferences"）

### §1.2 File length / cohesion

- 原则：**modular + clean**——一个 file 做一件事；跨 module 真的会复用的就抽 utils
- **不是硬上限**：file 行数本身不是 KPI；不要为凑数 pre-emptively 拆 file，也不要"我先 monolith 写完再拆"
- 参考：camera_reloc 最大 file `camera_relocalization_env.py` = 434 行；mental_rotation = 327 行——都不是为了 hit "≤400" 拆的，是为了 responsibility cohesion 拆的
- **判断 trigger**：(1) 单 file 含两个明显不同 responsibility（如 env logic vs preprocessing math）；(2) 同样的逻辑被另一 task 需要复用；(3) 一段独立单元 testable 的 algorithm（如 demo gen / FOV-IoU 计算）→ 拆 `_utils.py`
- **判断 anti-trigger**：单纯"行数多"但全是 lifecycle / 同 responsibility → **不**拆

### §1.3 PR 红线（CR PR review locked）

- ❌ **不动 `spatial_gym_core/`**（base_env.py / vlm_env.py / orchestrator.py / metrics.py / utils/* — 唯一允许差异：`spatial_gym/__init__.py` 的 3 行 `pkgutil.extend_path` namespace helper）
- ❌ **不动 `spatial_gym_figural/`**
- ❌ **不动 `scripts/`**（evaluate.py / run_forward_dynamics.py 等）
- ✅ 只动 `spatial_gym_environmental/.../novel_path_discovery/` + 在 environmental shared 层新加文件（如有 §6 决议） + `assets/utils/generators/environmental/...`
- ✅ **fov_iou-style late-bound metric 走 `_step_info["extras"]` channel**（不动 core）

### §1.4 Naming（CLAUDE.md "Naming"）

| 项 | 形式 |
|---|---|
| Scene cfg | `NovelPathDiscoverySceneCfg(BaseSpatialSceneCfg)` |
| Env class | `NovelPathDiscoveryEnv(BaseSpatialEnv)` |
| Env cfg | `NovelPathDiscoveryEnvCfg(BaseSpatialEnvCfg)` |
| VLM env | `NovelPathDiscoveryVLMEnv(BaseMultiTurnVLMEnv)` |
| VLM cfg | `NovelPathDiscoveryVLMEnvCfg(VLMEnvCfg)` |
| Gym ID | `"SpatialGym-NovelPathDiscovery-v0"` （**禁止** `NovelPath` / `NPD` 缩写） |
| Log / prim prefix | `NovelPathDiscovery_...` |
| FD-MC gym ID | `"SpatialGym-NovelPathDiscovery-FD-MC-v0"`（如开 FD-MC） |

### §1.5 Cfg boundary（CLAUDE.md "Strict config boundaries"）

- `EnvCfg` / `VLMEnvCfg` / `AgentCfg` / `OrchestratorCfg` **互不嵌套**
- `@configclass` 给 env-side cfg（SceneCfg / EnvCfg / VLMEnvCfg）；`@dataclass` 给 agent / orchestrator / 数据结构

### §1.6 Action set

- `action_set` 字段**不含 `noop`** — base 会自动在 index 0 prepend
- 用 `make_act_idx(ACTIONS)` 自动生成 ACT_IDX；**禁止**手算 index 常量
- `ACTION_RE` 用 `\b...\b` word boundary（避免 prefix 误匹配；与 CR post-sync 一致）

---

## §2. 框架集成契约（必须严格遵守）

### §2.1 State API（`doc/state-api-refactor.md`）

- **override `step_states(actions: Tensor) → dict | None`** —— 算 state 转移 + mutate per-env buffer + return 副作用 dict（合并进 `_step_info`）
- **不要 override `_pre_physics_step`** —— base 已经做了 lifecycle
- **`commit_states(env_ids=None)`** —— buffer → sim（不含 render）
- **`set_states / get_states`** —— 走 `StateNode.to_tensors / from_tensors`（默认 impl 通常零 override；如 PoseState 三个 scalar field 直接复用）
- **`_render_warmup` / `_sync_and_render`** —— 全部 batched；子类**不要**回退到 Python loop

### §2.2 VLM API（`source/spatial_gym_core/spatial_gym/core/vlm_env.py`）

- 继承 `BaseMultiTurnVLMEnv`（**不是** `BaseVLMEnv`）
- `sample_random_action(env_idx, rng: random.Random) → str` —— 用注入的 `rng`，**不用** stdlib `random` 全局或 `torch.rand`
- `parse_action(text, env_idx) → {"action": str | None}` —— 失败返回 `{"action": None}`（**不**抛异常；base fallback to NOOP）
- `parse_action` 优先 `extract_answer_tag(text) or text`（先取 `<answer>...</answer>`，再 fallback）
- `get_system_prompt` —— base 自动 append `<answer>...</answer>` 指令 (`with_answer_tag`)；子类用 `super().get_system_prompt().format(step=cfg.move_step)`
- `_extract_images` —— 用 `core.utils.image.to_uint8_rgb()`，禁止手写 float→uint8
- `format_observation(env_idx, info) → str` —— 含 `IMAGE_PLACEHOLDER` 占位符的字符串

### §2.3 Orchestrator（`source/spatial_gym_core/spatial_gym/core/orchestrator.py`）

- `OrchestratorCfg.max_turns` —— 全局 turn cap；NPD 配 **25**（详 §4.5）
- `for turn in range(max_turns)` 是 orchestrator 的循环；env 端不要自己限 turn

### §2.4 Metrics（`source/spatial_gym_core/spatial_gym/core/metrics.py`）

- `{Task}Metrics(BaseTaskMetrics)` —— `compute(trajectories, task_settings=None, episode_info=None) → RunMetrics`
- 必须 `super().compute(...)` 起步，再往 `result.per_env / result.scalars` 填字段
- NOOP 过滤用 `self.real_turns(traj)`（**不**自己写 list comprehension）
- 顶部 docstring 加 "Consumes `episode_info` keys" 表 + "Reads `fov_iou` from extras subdict" 表（mirror CR / figural）
- Late-bound 指标（NPD 这里是 success / turn_count / step_count / final fov_iou-like）走 **`_step_info["extras"]` channel**，metrics 从 `traj[-1]["extras"]` 读

---

## §3. CR PR review 关键 lesson（NPD 必须 mirror）

源：`camera_relocalization/pr_review_3.txt` + `pr_review_3_feedback.txt` + 4 个 pr_comment_*.txt

| 类型 | 要点 |
|---|---|
| **Template alignment** | 严格 mirror **mental_rotation**（学长亲写最新版）+ camera_relocalization（post-sync）。文件结构、import 顺序、类定义顺序、方法签名风格、docstring 风格、section 分隔符**完全一致** |
| **Section dividers** | **禁止全角字符**（`── ──` / `── ──` / `═ ┌ ┐ └ ┘ ├ ┤ ┬ ┴ ┼` 等）；用 `# -- section --` 或 `# ---` 等 ASCII |
| **Constants** | `ACTIONS` / `ACT_IDX` / `ACTION_RE` / `YAW_ANGLES`（如复用） 等**命名无下划线前缀**；`math.pi/2` 等可读表达式，不要硬编码 `1.5707963` |
| **`_done_requested` 累积式** | 即使 NPD 无 done action，**还是用同等 latched-flag 模式**（如 `_goal_entered` / `_step_count_exceeded`）：`flag = flag | new_condition` |
| **Lighting preset** | 用 dataset_type → preset 表；NPD 跟 CR 共享同样的 (interioragent / internscenes-gen / scenesmith) lighting |
| **`PoseState` / `StateNode`** | **零 override**（默认 `to_tensors` / `from_tensors` 基于 dataclass fields + dtype 推断，scalar long 字段直接走）|
| **`@configclass` vs `@dataclass`** | env-side cfg = `@configclass`；wrapper / agent / state struct = `@dataclass(frozen=True)`（如 `PoseState`）；`WalkableData` / `VisibilityData` 类型 = `@dataclass` |
| **不在 task 里另起炉灶** | 任何 core 提供的 helper（`select_and_flatten_assets` / `derive_seed` / `make_per_env_torch_generators` / `make_act_idx` / `extract_answer_tag` / `with_answer_tag` / `to_uint8_rgb` / `set_camera_view_from_env` / `BaseTaskMetrics.real_turns` / `IMAGE_PLACEHOLDER`）必须直接用，**禁止**自己写 |
| **`@hydra_task_config`** | 通过 `gym.register` 的 `entry_point` 生效，AppLauncher 在入口脚本先 init |
| **`apply_forward_tensor` 等** | navigation_utils 共用代码：**严格 reuse**，扩展时改原文件而不是 fork |

---

## §4. Locked 实施细节（已 close 的设计点；编号沿用 I-x 但内容审过）

### §4.1 Step + Turn budget（lock）

公式：`max_step = ⌈0.85 × L_demo⌉`，L_demo ∈ [⌈1.5·L_opt⌉, ⌊1.75·L_opt⌋]（L_cur 是 integer，等号检查 effectively floor 上界）

| L_opt | L_demo 下界 | max_step | slack | L_demo 上界 | max_step | slack |
|---|---|---|---|---|---|---|
| 6 | 9 | 8 | +2 | 10 | 9 | +3 |
| 8 | 12 | 11 | +3 | 14 | 12 | +4 |
| 10 | 15 | 13 | +3 | 17 | 15 | +5 |
| 12 | 18 | 16 | +4 | **21** | **18** | +6 |

→ `step_count` 是 env-level truncation 依据；`turn_count` 是 orchestrator-level cap

**Turn budget**：`OrchestratorCfg.max_turns = 25`（固定，不随 L_opt 变化）
- 最坏 L_opt=12 → max_step=18；25 - 18 = 7 turn slack 给 parse-fail / NOOP
- orchestrator (`orchestrator.py:86`) `for turn in range(max_turns)` 全局兜底
- **架构上不动 env**：env 端 `_get_dones` 只做 step_count 截断；orchestrator 兜底 NOOP 死循环

### §4.2 Goal-cell entry semantics（apply_forward_tensor 扩展）

- 检查粒度：每个 sub-step (cur, mid, end) 都查（不只查 end）
- Goal 判定：**只比 position** (ix, iy)，不比 yaw
- 进入瞬间：`move_forward N` partial-execute（walked cells 计 step），sequence 终止
- **与 blocked 不对称**：blocked 全 revert，Goal entry partial walk

`apply_forward_tensor` 需要扩展：原签名返回 `(new_pos, blocked)`，需多返回 `goal_entered: tensor[N] bool` + `walked_cells: tensor[N] int`。

**接入点**：扩展后的返回值在 `step_states(actions)` 里用——更新 `self._pos_idx` / `self._yaw_idx` buffer，副作用通过 `return {"action_failed": ..., "extras": {"walked_cells": ..., "turn_count": ...}}` 流出（base merge 到 `_step_info`）。`_get_dones` 读 `self._goal_entered` 标记 terminated。

**实施风险**：扩展 `apply_forward_tensor` 影响 CR（共用）；要么在 CR 那侧加默认参 `check_goal: bool = False` 让 CR 行为不变；要么把扩展版本另起一个函数。详 §8 Q3。

### §4.3 多 action sequence per turn（state-API lifecycle）

每 turn 每 env 输入不同长度 sequence；wide tensor encoding + masking：

```text
1. VLM env parse 输入 → encode 成 wide tensor
   shape (N, K) where K = max_sequence_len_across_envs
   row layout: [act_idx_0, mult_0, act_idx_1, mult_1, ...]
   NOOP padding for shorter sequences

2. env.step_states(actions) once:
   - Python loop over sub-positions (column pair)
   - per sub-position: active mask = (mask AND not blocked AND not goal_entered)
   - apply forward / turn to masked envs (batched)
   - update blocked / goal_entered / walked_cells / _pos_idx / _yaw_idx

3. base lifecycle:
   - _step_info merge
   - commit_states()  → 推 final pose
   - _render_warmup() → 渲染最终 pose

4. _get_observations() → returns single image of final pose
```

**关键**：column loop 是 Python（column 数 ≈ max sequence length ≈ 5-10），但**每 column 内部全 batched**。GPU 友好。

**Open**：tensor layout 细节（每 column 的 multiplier 怎么 pack；NOOP padding 数值）— Q6。

### §4.4 S/G state-state IoU pair pre-filter（lock at 0.35）

**动机**：S 和 G 视野不能重叠太多，否则 task 退化为"识别已见物体"。

**公式**（preprocess 阶段算）：
```python
S_idx = state_to_idx[(S.x, S.y, S.yaw)]
G_idx = state_to_idx[(G.x, G.y, G.yaw)]
inter = overlap[(min(S_idx, G_idx), max(S_idx, G_idx))]  # from visibility.json
union = W_sums[S_idx] + W_sums[G_idx] - inter
state_iou = inter / union if union > 0 else 0.0
```

**Threshold**：**0.35** lock（drop 48.2% → 保留 51.8%，~10,054 pair 跨 13 scene）

**Dump 位置**：✅ closed — 进 shared `pair_candidates.json`（phase-1 输出）— 详 §6.3

### §4.5 max_turns lock at orchestrator level（不在 env 里）

详 §4.1 末段。重申：**架构上不动 env、不动 core**。NPD 跟所有 task 共用 `OrchestratorCfg.max_turns` 字段，eval/train 配 25。

---

## §5. 复用 plan vs 重写 plan

### §5.1 来自 `spatial_gym_core/`（直接 import — 必做）

| 项 | 来源 | 用途 |
|---|---|---|
| `BaseSpatialEnv` | `core.base_env` | env 基类 |
| `BaseMultiTurnVLMEnv` | `core.vlm_env` | VLM env 基类 |
| `BaseTaskMetrics` | `core.metrics` | metrics 基类 |
| `StateNode` | `core.dynamics.base` | state I/O 抽象 |
| `select_and_flatten_assets`, `AssetEntry` | `core.assets` | manifest 加载 + K×B 展开 |
| `make_per_env_torch_generators` | `core.utils.rng` | per-variation seeded torch generator |
| `derive_seed` | `core.utils.seed` | derive sub-seed by namespace |
| `make_act_idx` | `core` | ACTIONS → ACT_IDX 自动表 |
| `extract_answer_tag`, `with_answer_tag`, `ANSWER_TAG_INSTRUCTION` | `core.utils.answer_tag` | `<answer>` parse + system prompt 注入 |
| `to_uint8_rgb` | `core.utils.image` | float → uint8 RGB |
| `set_camera_view_from_env` | `core.utils.camera` | 写 camera pose（per-env-local frame）|
| `IMAGE_PLACEHOLDER` | `core.vlm_env` | format_observation 占位符 |
| `XformCfg` | `core.utils.usd` | USD xform 配置 |
| `RandomProxyAgent` | `core.agents` | random eval agent，注入 per-env `rng` |
| `MultiTurnOrchestrator`, `OrchestratorCfg` | `core.orchestrator` | eval / train 循环 |

### §5.2 来自 camera_relocalization → 共享 `environmental/` root（refactor scope）

CR 的 navigation 相关代码要从 `camera_relocalization/` 抽到 `environmental/` root。**这部分改动会 touch CR 现有文件**（user/学长 confirmed OK，参 user principle 4）。

| 代码 | 当前位置 | 移到 | 用途 |
|---|---|---|---|
| `PoseState(StateNode)` | `camera_relocalization/constants.py:71` | `environmental/constants.py` | 两 task share state buffer |
| `YAW_ANGLES`, `FORWARD_DX`, `FORWARD_DY` | `camera_relocalization/constants.py` | `environmental/constants.py` | 4-yaw direction |
| `ACTION_HELP_TEMPLATE` | `camera_relocalization/constants.py:57` | `environmental/constants.py` | 4-action 描述文本 |
| `apply_forward_tensor`（扩展加 `check_goal=False`） | `camera_relocalization/navigation_utils.py:95` | `environmental/utils/navigation.py` | NPD 传 `check_goal=True` 拿 goal_entered + walked_cells |
| `build_adjacency_tensor` | `camera_relocalization/navigation_utils.py:64` | `environmental/utils/navigation.py` | walkable → adjacency |
| `WalkableData`, `load_walkable_data`, `load_variation` | `camera_relocalization/scene_utils.py` | `environmental/utils/scene.py` | manifest 加载 |
| `VisibilityData`, `load_visibility`, `load_visibility_for_variation` | `camera_relocalization/scene_utils.py` | `environmental/utils/scene.py` | FOV-IoU + state_iou 数据源 |
| `configure_lighting` | `camera_relocalization/scene_utils.py:237` | `environmental/utils/scene.py` | dataset → preset |
| `ACTIONS`, `ACT_IDX`, `ACTION_RE`, `DIFFICULTY_MAX_STEPS`, `DIFFICULTY_CONSTRAINTS` | `camera_relocalization/constants.py` | **留 CR**（task-specific：含 `done` action / tier-based max_steps） | CR 自己用 |
| `sample_pair_for_tier` | `camera_relocalization/navigation_utils.py:26` | **留 CR** | CR 自己 sample；NPD 写自己的 |

NPD 直接 import shared:

```python
from spatial_gym.environmental.constants import (
    PoseState, YAW_ANGLES, FORWARD_DX, FORWARD_DY, ACTION_HELP_TEMPLATE,
)
from spatial_gym.environmental.utils.navigation import (
    apply_forward_tensor, build_adjacency_tensor,
)
from spatial_gym.environmental.utils.scene import (
    WalkableData, VisibilityData, load_variation, configure_lighting,
)
```

### §5.3 NPD 全新（task 独有）

- Demo 阶段机制（任何 task 都没有 passive playback）
- Corridor 计算（state-step shortest path 并集）
- Waypoint k=1 demo 生成算法
- **state_iou_SG 计算**（preprocess 阶段，从 visibility.json overlap + W_sums 算）
- **Action sequence per turn**（wide-tensor lifecycle）⭐ 与所有现有 task 都不同
- F1 difficulty `L_demo × (1 + (1 − FOV_iou))`
- Metrics: `success × path_eff × turn_eff`，turn-count penalty `1/(1 + 0.05·(turn − 1))`
- max_step per-pair（`⌈0.85·L_demo⌉`，随 episode 变化；不是固定 `DIFFICULTY_MAX_STEPS`）

### §5.4 来自 figural（参考模式，不实际 import）

- mental_rotation 是**学长亲写最新模板**，严格对照文件结构、类顺序、方法签名、docstring 风格
- 各 figural task 都有 `{task}_utils.py`（rotation_utils / voxel_utils / relation_utils） — task-specific math 提取的范式

---

## §6. 文件 layout 提案（待 §8 Q2/Q4 决议）

### §6.1 NPD task 目录（确定）

```
source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/
├── __init__.py                       # gym register (主版本; FD-MC 推迟见 §10 Phase G)
├── constants.py                      # NPD-specific: ACTIONS (4个，无 done), ACT_IDX, ACTION_RE
│                                     # imports shared from environmental.constants
├── novel_path_discovery_env_cfg.py   # SceneCfg + EnvCfg + VLMEnvCfg
├── novel_path_discovery_env.py       # Env + VLMEnv 主体
├── novel_path_discovery_metrics.py   # Metrics
└── demo_utils.py                     # keyframe extraction (runtime); demo 生成本身 preprocess 阶段写好
```

→ FD-MC graph (`novel_path_discovery_graph.py`) **第一版不写**（Q8 closed），单独 PR 时设计 NPD-specific FD-MC framing

### §6.2 共享 layer（✅ Q2 / Q4 closed — 学长 2026-05-14 拍板）

**Layout 确定**：root-level `environmental/constants.py` + `environmental/utils/`，不带下划线特殊命名、不污染 core。

```
source/spatial_gym_environmental/spatial_gym/environmental/
├── __init__.py
├── constants.py                    # env-domain shared constants
│   ├── PoseState(StateNode)        # (pos_ix, pos_iy, yaw_idx)
│   ├── YAW_ANGLES                  # 4-yaw radians tensor
│   ├── FORWARD_DX, FORWARD_DY      # per-yaw direction
│   └── ACTION_HELP_TEMPLATE        # 4-action 描述文本 (无 done)
│
├── utils/
│   ├── __init__.py                 # re-export
│   ├── navigation.py               # batched navigation primitives
│   │   ├── build_adjacency_tensor
│   │   └── apply_forward_tensor    # 扩展加 check_goal=False / goal_pos 默认参 (Q3 = (a))
│   └── scene.py                    # walkable / visibility / lighting infra
│       ├── WalkableData(@dataclass), VisibilityData(@dataclass)
│       ├── load_walkable_data, load_variation
│       ├── load_visibility, load_visibility_for_variation
│       └── configure_lighting
│
├── camera_relocalization/          # 瘦身后（CR PR 一起 touch）
│   ├── ... (env / env_cfg / metrics / graph 不变) ...
│   ├── constants.py                # 只留 CR-specific: ACTIONS (含 done), ACT_IDX, ACTION_RE, DIFFICULTY_MAX_STEPS, DIFFICULTY_CONSTRAINTS
│   └── navigation_utils.py         # 只留 sample_pair_for_tier (CR-specific)
│   # scene_utils.py: 全部移出后删
│
└── novel_path_discovery/
    ├── ... (env / env_cfg / metrics / graph) ...
    ├── constants.py                # NPD-specific: ACTIONS (4个，无 done), ACT_IDX, ACTION_RE, system_prompt 模板
    └── demo_utils.py               # corridor + waypoint k=1
```

**Import 示例**（任意 env task）：
```python
# task-level env.py 顶部
from spatial_gym.environmental.constants import (
    PoseState, YAW_ANGLES, FORWARD_DX, FORWARD_DY, ACTION_HELP_TEMPLATE,
)
from spatial_gym.environmental.utils.navigation import (
    apply_forward_tensor, build_adjacency_tensor,
)
from spatial_gym.environmental.utils.scene import (
    WalkableData, VisibilityData, load_variation, configure_lighting,
)
from .constants import ACTIONS, ACT_IDX, ACTION_RE  # task-specific
```

**为什么这种 layout**：
- 不跨 task import（symmetry with user 原则）
- 不污染 core（不像 Candidate 2 把环境 walkable 塞 core/utils）
- 不新建 `_shared/`-style namespace（不像我之前的 Candidate 1）
- 跟 `core/` 自己的 `core/constants/` 缺失但 `core/utils/`、`core/scenes/` 命名风格对齐
- figural 没这层是 OK 的（figural tasks 真的没多少 shared utility 可抽）

**对 CR PR 的影响（要跟学长确认 scope）**：
- `camera_relocalization/constants.py` 砍掉 ~30 行（共享部分搬出）
- `camera_relocalization/navigation_utils.py` 砍掉 ~120 行（只剩 sample_pair_for_tier）
- `camera_relocalization/scene_utils.py` 整体 delete（内容全去 env/utils/scene.py）
- 共 ~440 行从 CR 移到 env-shared；NPD 不写一行重复代码

### §6.3 Preprocess pipeline restructure（✅ closed 2026-05-14）

**拆分点**：BFS + (S, G) 候选枚举之后 → 前 shared，后 task-specific

#### Pipeline 数据流

```
[Scene USD]
  ↓ walkable_grid/ (per-dataset_type scene loader)
[walkable_cells.json]
[walkable_grid.png]
  ↓ shared phase-1 script
  ├─ state graph 构造 (cells × 4 yaw)
  ├─ per-state FOV ray-cast → per-state visible cells
  ├─ aggregate W_sums + sparse pairwise overlap matrix
  ├─ reverse BFS from each state → bfs_distance for any (S, G)
  ├─ enumerate (init, goal) pairs (connected + walkable)
  └─ per-pair state_iou_SG (cheap derive from overlap + W_sums)
[visibility.json]         # config + states + W_sums + sparse overlap  (CR-runtime-friendly)
[fov_cells.json]          # 🆕 per-state visible cells sparse list  (preprocess-only)
[pair_candidates.json]    # 🆕 shared per-pair info (init, goal, L_opt, state_iou)
       ↓                                          ↓
[CR phase-2]                              [NPD phase-2]
precompute_cr_difficulty.py               precompute_npd_demo.py
- reads pair_candidates + visibility      - reads pair_candidates + fov_cells + visibility
- compute D-score per pair                - filter L_opt ∈ [6, 12]
- assign tier d1/d2/d3                    - filter state_iou ≤ 0.35
                                          - run waypoint k=1 demo gen
                                          - compute L_demo, grid_iou, fov_iou
                                          - compute F1 d_score, assign tier d1/d2/d3
[camera_relocalization/pairs.json]        [novel_path_discovery/pairs.json]
       ↓                                          ↓
generate_cr_manifest.py                   generate_npd_manifest.py
[manifest_cr.json]                        [manifest_npd.json]
```

#### Scene dir 文件 layout（Option A — per-task subdir）

```
test_subset/<dataset>/<scene>/
├── walkable_cells.json              # 不变
├── walkable_grid.png                # 不变
├── visibility.json                  # 不变 (CR runtime-friendly aggregates)
├── fov_cells.json                   # 🆕 per-state cells (preprocess-only, NPD demo gen 用)
├── pair_candidates.json             # 🆕 shared phase-1 输出 (init / goal / L_opt / state_iou)
├── camera_relocalization/
│   └── pairs.json                   # CR-only phase-2 (rename from difficulty_scores.json)
└── novel_path_discovery/
    └── pairs.json                   # NPD-only phase-2 (含 demo path)
```

#### Asset generators 目录结构

```
assets/utils/generators/environmental/
├── walkable_grid/                       # ← MOVE UP from camera_relocalization/
│   └── ... (grid / fov / geometry / render / dataset_*)
├── precompute_state_graph.py            # ← NEW; shared phase-1: state graph + FOV + pairs + state_iou
├── camera_relocalization/
│   ├── run_preprocess.sh                # 调 shared + CR-specific 两步
│   ├── precompute_cr_difficulty.py      # 只 CR phase-2 (~150 行)
│   └── generate_cr_manifest.py
└── novel_path_discovery/                # ← NEW
    ├── run_preprocess.sh
    ├── precompute_npd_demo.py           # NPD phase-2: state_iou filter + demo gen + F1 + tier
    └── generate_npd_manifest.py
```

→ Shared phase-1 落位单文件 `precompute_state_graph.py`（不抽子 package；~400 行可控）。CR 的 `batch_precompute.py` (多 scene 并行 driver) 留在 `camera_relocalization/`（只 CR pipeline 用；NPD 自己写 driver in `novel_path_discovery/run_preprocess.sh`）。

#### Schema：`pair_candidates.json`（shared phase-1）

```json
{
  "config": {"grid_step": 0.25, "fov": {...}, "n_states": N},
  "stats": {"n_pairs": int, "state_iou_mean": float, "state_iou_p50": float},
  "states": [[ix, iy, yaw], ...],
  "pairs": [
    {"init_idx": int, "goal_idx": int, "L_opt": int, "state_iou": float},
    ...
  ]
}
```

→ pair 用 state_idx 紧凑表示（节省 ~30% disk vs 重复存 tuple）。下游 phase-2 用 `states[idx]` 反查 + denormalize 到自己的 `pairs.json`（runtime self-contained）。

#### Schema：`fov_cells.json`（shared phase-1，preprocess-only）

```json
{
  "config": {...},
  "states": [[ix, iy, yaw], ...],
  "cells_per_state": [
    [[ix, iy], ...],
    ...
  ]
}
```

→ 每 state ~50-200 visible cells。整个文件 ~800 KB-1 MB per scene。CR runtime 不 load；NPD preprocess 读它跑 demo gen + path FOV-IoU。

#### Schema：`<task>/pairs.json`（task phase-2）

**统一字段命名**（CR rename `len` → `L_opt`）：

| 字段 | CR | NPD |
|---|---|---|
| `init` | ✅ `[ix, iy, yaw]` | ✅ |
| `goal` | ✅ | ✅ |
| `L_opt` | ✅ (was `len`) | ✅ |
| `d_score` | ✅ (CR-specific 公式) | ✅ (F1 公式) |
| `tier` | ✅ `1\|2\|3` | ✅ |
| `fov_iou` | ✅ (S/G 终态 FOV-IoU) | ✅ (demo vs corridor path FOV-IoU) |
| `L_demo` | ❌ | ✅ |
| `state_iou` | ❌ | ✅ (S/G pair pre-filter 值) |
| `grid_iou` | ❌ | ✅ (demo vs corridor cell-set IoU) |
| `waypoint` | ❌ | ✅ `[ix, iy, yaw]` (anchor) |
| `demo_path` | ❌ | ✅ `[[ix, iy, yaw], ...]` |

**`camera_relocalization/pairs.json`**：

```json
{
  "config": {"max_steps": {"d1": 15, "d2": 20, "d3": 30}, ...},
  "stats": {"d1": 4157, "d2": 3063, "d3": 6270},
  "pairs": [
    {"init": [...], "goal": [...], "L_opt": int,
     "d_score": float, "tier": int, "fov_iou": float},
    ...
  ]
}
```

**`novel_path_discovery/pairs.json`**：

```json
{
  "config": {"len_lo": 1.5, "len_hi": 1.75, "iou_theta": 0.7,
             "fov_iou_lo": 0.7, "state_iou_cap": 0.35,
             "max_run": 3, "min_turns": 4,
             "tier_thresholds": [12, 15]},
  "stats": {"d1": 2137, "d2": 2338, "d3": 2148,
            "n_filtered_state_iou": 9339, "n_demo_accept": 6623},
  "pairs": [
    {"init": [...], "goal": [...], "L_opt": int, "L_demo": int,
     "state_iou": float, "grid_iou": float, "fov_iou": float,
     "d_score": float, "tier": int,
     "waypoint": [ix, iy, yaw],
     "demo_path": [[ix, iy, yaw], ...]},
    ...
  ]
}
```

#### Manifest entry schema（字段名跨 task 对齐）

`manifest_cr.json` / `manifest_npd.json` entries：

```json
{
  "id": "kujiale_0003",
  "usd": "<rel-path>",
  "dataset_type": "interioragent",
  "walkable_cells": "kujiale_0003/walkable_cells.json",
  "visibility": "kujiale_0003/visibility.json",
  "pairs": "kujiale_0003/<task>/pairs.json",       # ← 字段名 `pairs` (CR 把 `difficulty_scores` 改成 `pairs`)
  "difficulty_counts": {"d1": N, "d2": N, "d3": N}
}
```

→ CR PR 需同步把 manifest 字段 `difficulty_scores` 改 `pairs`、文件名 `difficulty_scores.json` 改 `pairs.json`（统一 task naming）。

#### 高效率 audit

| 维度 | ✓ |
|---|---|
| Runtime self-contained | ✓ env 启动只需 walkable + visibility + `<task>/pairs.json`；**无 join** |
| Phase 独立 re-runnable | ✓ tune NPD 参数只重跑 phase-2-NPD；shared phase-1 不重算 |
| Disk 占用 | ✓ ~5 MB/scene × 13 scene ≈ 65 MB；fov_cells.json 是大头 (~1 MB)，HF 上传 acceptable |
| 无冗余计算 | ✓ BFS / 每 state FOV / pairwise overlap 各算 1 次；state_iou 算 1 次复用 |
| Schema 对齐 | ✓ 跨 task 共享 param 命名 (init/goal/L_opt/d_score/tier/fov_iou)，extension 字段 NPD 独有 |
| 数据完整性 | ✓ 包括之前漏的 per-state FOV cells (fov_cells.json) |

---

## §7. NPD 跟 figural 的差异（implementation 中要 attention 的点）

| 差异 | NPD 怎么做 |
|---|---|
| 没有 `done` action | terminated 由 `_goal_entered` 累积 flag 驱动；truncated 由 `step_count >= max_step` 驱动；orchestrator max_turns 兜底 |
| 多 action sequence per turn | `step_states` 内 Python column loop + batched mask（§4.3） |
| max_step 跟 L_demo 走 | 在 `_reset_idx` 里按 pair 算 `⌈0.85·L_demo⌉`，写进 per-env buffer；`_get_dones` 比较 `self._step_count[i] >= self._max_step[i]` |
| Goal entry partial-execute | `apply_forward_tensor` 扩展 per-cell goal check（§4.2） |
| Demo 阶段 | turn 0 一次性 inject 多张 keyframe image + action label 文本；用 `format_observation` 配 `IMAGE_PLACEHOLDER` 重复展开 |
| FOV-IoU 用法 | 跟 CR 同模式：env `_get_dones` 写 `self._step_info["extras"]["fov_iou"] = ...`；metrics 从 `traj[-1]["extras"]` 读 |

---

## §8. Open implementation decisions —— 决议状态

| # | 主题 | 状态 | 决议 |
|---|---|---|---|
| Q1 | state_iou_SG dump 位置 | ✅ closed 2026-05-14 | 进 shared `pair_candidates.json`（phase-1 输出）；runtime self-contained 在 `<task>/pairs.json` 里 denormalize |
| Q2 | shared environmental utils 落位 | ✅ closed 2026-05-14 | root-level `environmental/constants.py` + `environmental/utils/{navigation.py, scene.py}` — 详 §6.2 |
| Q3 | `apply_forward_tensor` goal check 扩展 | ✅ closed 2026-05-14 | (a) 加默认参 `check_goal: bool = False, goal_pos: Tensor \| None = None`；CR 行为不变 |
| Q4 | constants.py 复用形式 | ✅ closed 2026-05-14 | `env/constants.py` 放 shared (`PoseState`, `YAW_ANGLES`, `FORWARD_DX/DY`, `ACTION_HELP_TEMPLATE`)；每 task 自己 `constants.py` 放 task-specific (`ACTIONS`, `ACT_IDX`, `ACTION_RE`, 难度阈值) |
| Q5 | preprocess pipeline 拆分 | ✅ closed 2026-05-14 | Pre-A：`walkable_grid/` 上移 + shared phase-1 + per-task phase-2 子目录 — 详 §6.3 |
| Q6 | Action sequence tensor encoding | ⏳ implementation 时 prototype | column-pair vs split-column / NOOP padding 数值 / max sequence length cap — 不卡设计阶段，prototype 时定 |
| Q7 | `difficulty_counts` in manifest | ✅ closed 2026-05-14 | 用，schema 跟 CR 完全一致 (`{d1, d2, d3}`)；filter_fn 一样工作 |
| Q8 | FD-MC graph 是否开 | ✅ closed 2026-05-14 | 第一版 **不开**；NPD multi-turn 主流程跑通后，单独 PR 设计**NPD 专属的** FD-MC（NPD 是 2-phase shorter-path，FD-MC framing 跟 CR 不能照搬） |
| Q9 | per-pair demo persistence | ✅ closed 2026-05-14 | (A) preprocess dump `demo_path` 进 `<scene>/novel_path_discovery/pairs.json`；runtime 直接 load，不重算 |
| Q10 | system prompt template 位置 | ✅ closed 2026-05-14 | mirror CR：`ACTION_HELP_TEMPLATE` 在 `env/constants.py`（4-action 描述）；NPD 自己的 Objective / Strategy 段拼接在 `novel_path_discovery_env_cfg.py:VLMEnvCfg.system_prompt_template` 默认值里 |
| Q11 | CR manifest 字段 `difficulty_scores` rename | ✅ closed 2026-05-14 | rename → `pairs`（filename 同步 `difficulty_scores.json` → `pairs.json`）；为跨 task 一致 |
| Q12 | CR `pairs.json` `len` 字段 rename | ✅ closed 2026-05-14 | rename → `L_opt`（理论命名更清楚 + 跨 task 一致） |
| Q13 | fov_cells.json 单独文件 vs 进 visibility.json | ✅ closed 2026-05-14 | **单独文件**（visibility.json 保持 runtime-friendly aggregates；fov_cells.json preprocess-only，CR runtime 不 load） |

→ **§8 全部 closed（除 Q6 留 prototype 决定）**，可以进 §10 workflow。

---

## §9. 杂项（待 implementation 时定）

- **State buffer 名**：`_pos_idx (N, 2 long)` / `_yaw_idx (N long)` / `_goal_pos_idx` / `_goal_yaw_idx` / `_bfs_distance` / `_goal_entered` / `_step_count` / `_max_step` / `_turn_count` — 跟 CR 命名贯通
- **`PoseState(StateNode)` reuse**：Q4 closed → NPD 直接 `from environmental.constants import PoseState`，不另起 PathState
- **Camera 配置**：继承 CR 默认（width / height / FOV / move_step=0.5m / nav_height=1.6m）；NPD 没必要 override
- **`_get_dones` 必须 override**：truncate when `step_count >= max_step`；terminate when `goal_entered`；`_step_info["success"] = goal_entered`；`_step_info["extras"] = {"turn_count": ..., "step_count": ..., "fov_iou": ...}`
- **`turn_count` tracking**：env 维护 `self._turn_count (N long)`，每 `step_states` 被调 `+= 1`（含 NOOP / parse-fail）
- **NOOP / parse-fail 不扣 step**：only `move_forward` walked cells + `turn_*` 各扣 1 step；NOOP turn → `_step_count` 不变；`_turn_count` 自增
- **BFS path tie-break**：seeded shuffle（用 `derive_seed(scene_id, (S, G), namespace="demo")`），保证 reproducible + 不同 pair 不撞同一条
- **FD-MC**：见 Q8；如果开，按 CR `camera_relocalization_graph.py` 模板写 + 在 `__init__.py` 注册第二 gym ID + 加 `task_graph_entry_point` / `fd_cfg_entry_point` / `vlm_cfg_entry_point`

---

## §10. 实施工作流

### §10.0 工作纪律（每个 step 都按这个走）

**逐 step 干 + 逐 step 验证 + 关键 gate 暂停跟 user 确认**。这不是 ceremony——大工程靠 disciplined sub-step verification 才能避免改完一大堆才发现底层错了。

1. **每个 small step 开干前**：再 read 一遍参照（mental_rotation / camera_relocalization 对应文件 + 相关 tracker_*.md 段落）；如果某 step 的 spec 还不够具体，**先 chat 跟 user 对齐，不要自己拍板**。
2. **每个 small step 干完**：自我 audit（参 §1 / §2 / §3 红线 + §11 mapping）；能跑就跑（unit smoke / import / lint / 局部 eval）；不能跑就 manually trace。把 audit + 结果汇报给 user。
3. **Phase 边界**：每 phase 结束前显式跟 user 对齐一次——"Phase X 这些改动 / 这些验证 / 这些待跑实验"，**明确等 user 说 go 才进 Phase X+1**。
4. **Mirror priority**（NPD 怎么对齐其它 task）：
   | 优先级 | 参考 task | 用途 |
   |---|---|---|
   | 1st 模板权威 | **mental_rotation**（学长亲写）| 文件结构 / 类方法顺序 / docstring 风格 / `parse_action` 返回结构 / `format_observation` 占位符 / `sample_random_action` 签名（接 `rng: random.Random`）|
   | 2nd 同 navigation 场 | **camera_relocalization**（post-sync）| navigation utils 的 batched tensor pattern / `apply_forward_tensor` 用法 / `_write_camera_poses` lifecycle / per-variation walkable / lighting preset / FOV-IoU metric 通道 |
   | 3rd FD-MC 时再看 | **active_closure**（学长 FD-MC 改动最近）| FD-MC graph / single-turn framing / `task_graph_entry_point` 注册 |
   优先按 1st，不一致时 1st 胜出；1st 没显示的（例：navigation 特有 lifecycle）按 2nd。

5. **不实现没讨论清楚的部分**：如果一个 sub-step 触到 §8 Q6（action sequence tensor encoding）这种 still-prototype-only 的项，**先停下来 chat**，不要 unilaterally 决定 layout 后 commit。
6. **遇到障碍**：先 root-cause（参 CLAUDE.md "When you encounter an obstacle"），不要绕过 / 加 fallback / 加 try-except 掩盖。
7. **不主动跑 FD-MC / CR test / CR viz 这些 Phase G 的内容**（详 phase order）。

### §10.1 Phase 顺序（先 NPD multi-turn → user gate → CR side → FD-MC）

```
Phase A (shared refactor) → Phase B (preprocess restructure) → Phase C (NPD env)
  → Phase D (NPD preprocess) → Phase E (NPD doc + smoke + viz HTML)
  → 🛑 USER GATE 1：user 用 viz HTML + GPT-5.4 输出逐项 verify NPD multi-turn 全 OK
  → Phase F (CR side: 补 CR viz + CR smoke + 边界 test)
  → 🛑 USER GATE 2：user 确认 CR side 没问题
  → Phase G (FD-MC：CR FD-MC + NPD FD-MC，两个都到这里再做)
  → Phase H (Final PR：CR `_write_camera_poses` bug fix + 所有 phase 改动一起提)
```

### Phase A: Shared environmental refactor（先动 CR 现有代码，要小心）

1. **建 `environmental/constants.py`** + `environmental/utils/` 骨架（按 §6.2）
   - **验证**：import 不报错；mental_rotation / camera_relocalization eval 一次跑通（refactor 前 reference run）
2. **抽 CR 的 shared 部分**（§5.2 表格）→ navigation_utils / scene_utils / constants 拆出 task-specific 部分
   - **验证**：import path 全部 update；diff 只动了 §5.2 表里允许的 file；CR `_write_camera_poses` bug fix 在这一步 preserve
3. **扩展 `apply_forward_tensor`** 加 `check_goal: bool = False, goal_pos: Tensor | None = None`（Q3）
   - **验证**：默认参 `check_goal=False` 时返回签名 + 行为跟原版完全一致（CR 端无 diff）；新签名加 `goal_entered: Tensor | None` + `walked_cells: Tensor | None` 仅在 `check_goal=True` 时非 None
4. **smoke CR（regression）**：跑 `scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random env.num_variations=2 env.num_repeats=2` 至少 d1 / d2 / d3 都过一遍——`success_rate` 跟 refactor 前 baseline ±5% 之内

→ **Phase A 完了 chat user**："这里我动了 X / Y / Z，跑了什么验证，下面准备开 Phase B"。

### Phase B: Preprocess pipeline restructure（按 §6.3）

5. **`walkable_grid/` 上移**到 `assets/utils/generators/environmental/walkable_grid/`
6. **shared phase-1 script** `precompute_state_graph.py`：拆 `precompute_difficulty.py` 的 BFS / per-state FOV / overlap 部分出来；新增 dump `pair_candidates.json` + `fov_cells.json`
7. **CR phase-2** `precompute_cr_difficulty.py`：只算 D-score + tier，输出 `<scene>/camera_relocalization/pairs.json`（**改 schema**: `len` → `L_opt`）
8. **CR manifest rename**：`difficulty_scores` 字段 → `pairs`（§6.3 manifest schema）；CR `__init__` 读 manifest 时同步 update 字段名
9. **smoke CR (preprocess regression)**：重跑 1 个 scene preprocess → 跑 eval → confirm `success_rate` / `fov_iou` 数值跟 Phase A 末 baseline 一致

→ **Phase B 完了 chat user**：贴 schema diff + baseline regression 结果。

### Phase C: NPD task implementation（严格 mirror mental_rotation + camera_relocalization）

10. **NPD task 目录骨架**（§6.1）：`__init__.py`, `constants.py`, `novel_path_discovery_env_cfg.py`, `_env.py`, `_metrics.py`, `demo_utils.py`——**对照 [mental_rotation/__init__.py](../../../../../spatial_gym_figural/spatial_gym/figural/mental_rotation/__init__.py)**（不开 FD-MC 第二个 gym ID；Phase G 再加）
    - **验证**：`python -c "import spatial_gym.environmental.novel_path_discovery"` 不报错
11. **`*_env_cfg.py`**: SceneCfg + EnvCfg + VLMEnvCfg；**对照 [camera_relocalization_env_cfg.py](../camera_relocalization/camera_relocalization_env_cfg.py)**（scene 设置 / `action_space=2` / `__post_init__` / `task_settings`）
    - **验证**：`@configclass` env-side + `@dataclass` VLM-side；`max_episode_steps` 字段从 cfg 取（Phase E `__init__` 时按 pair 覆写）
12. **`constants.py`**：`ACTIONS = ("move_forward", "turn_left", "turn_right", "turn_back")`（4 个，无 done）、`ACT_IDX = make_act_idx(ACTIONS)`、`ACTION_RE = re.compile(rf"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?", re.IGNORECASE)`；从 `environmental.constants` import `PoseState, YAW_ANGLES, FORWARD_DX/DY, ACTION_HELP_TEMPLATE`
    - **验证**：跟 [camera_relocalization/constants.py](../camera_relocalization/constants.py) 命名 + 注释风格一致；NO 下划线前缀；NO magic number
13. **`*_env.py` 骨架**：`step_states` + `_get_dones` + `_reset_idx` + per-pair `max_step` (= `⌈0.85·L_demo⌉`) buffer + `_goal_entered` / `_step_count` / `_turn_count` 累积 flag
    - **`step_states` 实现**：先做单 action（mult=1 默认），先**不要**做 action sequence——Q6 (sequence tensor encoding) 是 prototype-time decision，要 chat 跟 user 对齐细节再开
    - **验证**：纯单 action 路径下，`step_states` 调用一次 → 一个 (act_idx, mult) 走完；`_get_dones` 在 goal_entered 时 terminate、step_count 超 max_step 时 truncate
14. **🛑 sub-gate：单 action 路径过了再 chat user 讨论 sequence layout (Q6)**，确认完再做 sequence 扩展
15. **Action sequence 扩展**（Q6 closed 后做）：wide-tensor `(N, K)` encoding + Python column loop + batched mask（§4.3）
    - **验证**：构造小 test case (sequence with blocked / goal entry)，trace `_pos_idx` / `_step_info["extras"]["walked_cells"]` 跟 §4.2 expected 一致
16. **`*_metrics.py`**：score = success × `(L_opt / used_steps)` × `1/(1 + 0.05·(turn_count − 1))` (`tracker_diff_metrics.md`)
    - **对照 [camera_relocalization_metrics.py](../camera_relocalization/camera_relocalization_metrics.py)**：顶部 docstring 加 "Consumes `episode_info` keys" 表 + "Reads `fov_iou` from extras subdict" 表；`super().compute()` 起步；NOOP 过滤用 `self.real_turns(traj)`
17. **`demo_utils.py`**：runtime 路径（**不算 demo**——demo 在 preprocess 写好；这里只 keyframe 提取 + format demo turn 0 prompt）

→ **Phase C 完了 chat user**：贴 file 长度 + 关键 method 摘要。

### Phase D: NPD preprocess pipeline

18. **`precompute_npd_demo.py`**：读 `pair_candidates.json` + `fov_cells.json` → filter state_iou ≤ 0.35 → filter L_opt ∈ [6, 12] → 跑 waypoint k=1 demo gen → 算 F1 d_score + tier → dump `<scene>/novel_path_discovery/pairs.json`
19. **`generate_npd_manifest.py`**：生成 `manifest_npd_*.json`（per dataset）
20. **跑 13 scene preprocess** → 验证 stats（accept ~50%，d1/d2/d3 比例 32/35/32）

→ **Phase D 完了 chat user**：贴每 scene accept 率 + difficulty bucket 实际分布。

### Phase E: NPD doc + smoke + viz HTML（user gate 准备）

21. **新建 [doc/tasks/novel-path-discovery.md](../../../../../../../doc/tasks/novel-path-discovery.md)**——**对照 [doc/tasks/mental-rotation.md](../../../../../../../doc/tasks/mental-rotation.md)**（参考 main 已经放进去的 senior 版）：
    - 顶部"通用静态检查"段（parse-fail / action-failed / max-step / sequence-truncation）
    - 几个 smoke command（random agent K=2 × B=1 per dataset；GPT-5.4 K=2 × B=1 per dataset）
    - 期望（demo turn 0 出 K 张 keyframe / turn 1+ 单张 CURRENT / blocked / goal entry / max_step truncation / fov_iou 在 `extras`）
22. **smoke (random agent)**：跑命令 + 自验 doc 里的期望全部 hit
23. **GPT-5.4 smoke**（K=2 × B=1 per dataset）：验证 LLM 完整链路（demo keyframe inject、active phase navigation、success / fov_iou metric）
24. **production-scale eval**：跨 13 scene × 3 difficulty 跑 baseline (random / gpt-5.4)
25. **可视化 HTML**：新建 `doc/visualizations/novel-path-discovery/`——参 `doc/visualizations.md` @jingwen 行（"env 主体写完后 1 张 scene + agent + goal 概览 + 1 段 random-agent run"）；HTML 形式接入 8889 port，user 用 GPT 看 trajectory 逐项 verify

→ **🛑 USER GATE 1**：**这里 stop**——把 viz HTML link + smoke summary 给 user，user 用 GPT-5.4 逐项 verify NPD multi-turn 是不是真的全部 OK。**等 user 明确 green-light 才进 Phase F**。

### Phase F: CR side（USER GATE 1 通过之后做；先 viz，再 test）

> 这部分对应 main 的 @jingwen todo："CR preprocess + manifest 验证 + 示例" + "CR smoke + 边界 + FD-MC + 示例"——FD-MC 段进 Phase G。

26. **CR preprocess viz**：`doc/visualizations/cr-preprocess/` —— 1 张 `walkable_grid.png` + 1 个完整 manifest entry JSON + 1-2 scene 的 init/goal pose 渲染图 + 该 entry 的 `fov_iou` / `bfs_distance` 数值（参 `doc/visualizations.md` 表里的 spec）
27. **CR smoke + 边界**（参 [doc/tasks/camera-relocalization.md](../../../../../../../doc/tasks/camera-relocalization.md) 的 3 个 smoke 段）：
    - Smoke 1：3 个 difficulty 各 K=2 × B=2 random run；check step 0 goal+init 两张图、truncation 上限、per-variation seed 共享
    - Smoke 2：blocked move + 多步全或无（`move_forward 3` sub-step blocked 全 revert）
    - Smoke 3：`done` 终止 + success 判定 + `fov_iou` 落盘
28. **CR viz**：`doc/visualizations/camera-relocalization/` —— start/goal pose overlay 到 walkable_grid + 1 段成功 trajectory image series（参 visualizations.md）

→ **🛑 USER GATE 2**：CR side 完了再次让 user 确认。

### Phase G: FD-MC（USER GATE 2 通过之后才做）

> FD-MC 是单独一层（single-turn supervised classification），用 task_graph + 不同 entry_point 装配出来；跟 multi-turn env 主体相互独立。

29. **CR FD-MC**：注册 `SpatialGym-CameraRelocalization-FD-MC-v0` 已存在；跑 [doc/dynamics/debugging-recipes.md](../../../../../../../doc/dynamics/debugging-recipes.md) recipe #1 / #3 / #10 / #11；输出落 `doc/visualizations/fd-camera-relocalization/`
30. **NPD FD-MC**：先 chat 跟 user 设计**NPD-specific** framing（NPD 是 2-phase shorter-path，跟 CR 不能照搬——可能 graph 节点 = state cell 4-yaw，action edge 跟 CR 同结构但 success 定义不同）
    - 注册 `SpatialGym-NovelPathDiscovery-FD-MC-v0` + `task_graph_entry_point` + `fd_cfg_entry_point` + `vlm_cfg_entry_point`（对照 [active_closure_graph.py](../../../../../spatial_gym_figural/spatial_gym/figural/active_closure/active_closure_graph.py) — 学长 FD-MC 改动最近的 task）
    - 跑 recipe #1 / #3 / #10 / #11；输出落 `doc/visualizations/fd-novel-path-discovery/`

→ **Phase G 完了 chat user**：贴 4 recipe 输出 + viz folder。

### Phase H: 测试归档 + PR

31. **测试脚本归档**：`tests_jingwen/novel_path_discovery/` 现有的（compare_methods / walkthrough_* / build_difficulty_html / sg_iou_analysis / render_demo_simulation / build_simulation_html / keyframe_stats）重新指向 v2 preprocess artifact，验证全 work；可能不全留——按 user 喜好决定是 trim 还是 archive
32. **新建 `tests_jingwen/novel_path_discovery/`** smoke wrappers：参 [tests_jingwen/camera_relocalization/](../../../../../../../tests_jingwen/camera_relocalization/) 模板（`run_camera_reloc_*.sh` + `validate_camera_reloc_preprocess.py`）→ `run_novel_path_*.sh` + `validate_novel_path_preprocess.py`
33. **PR 提交**：Phase A-H 改动 + CR `_write_camera_poses` bug fix 一起整理；CR-side 重命名 (`len → L_opt`, `difficulty_scores → pairs`) + util refactor 在 PR description 解释清楚——参 [memory:spatialgym_pr_workflow](../../../../../../../../.claude/projects/-home-user/memory/spatialgym_pr_workflow.md) (jingwen-dev → jingwen-clean reset+cherry-pick pattern)

---

## §11. User 6 原则 ↔ 本 doc 章节 mapping（final-review checklist）

| User principle (initial prompt) | 在哪里覆盖 |
|---|---|
| **P1**：参考 repo 所有 doc + 要求 | §0 必读 reference 列表（11 个 doc / spec） |
| **P2**：框架所有需要对接的内容 | §2 框架契约（State API / VLM API / Orchestrator / Metrics）+ §5.1 core import 表 |
| **P3**：CR PR 的 review 注意点（不改框架、torch-first、no magic numbers、file length、reuse、命名一致） | §1.1 (no magic / torch-first) + §1.2 (file length 看 responsibility cohesion，非硬上限) + §1.3 (PR 红线) + §1.4 (naming) + §3 (CR PR lesson 表) + §6.3 (跨 task param 命名 init/goal/L_opt/d_score/tier/fov_iou) |
| **P4**：精炼 + modular + 无 dead code + clean | §1.1 (code quality) + §1.2 (file length) + §6 (modular file 拆分) + §10 workflow Phase A 包含 CR 现有代码瘦身（删 dead code） |
| **P5**：CR 复用 + preprocess restructure | §5.2 (CR refactor scope 表，逐 file 标 "move / keep / extend") + §6.2 (env 共享 layer) + §6.3 (preprocess pipeline 数据流 + scene dir + manifest schema) |
| **P6 (a)**：figural 复用模式参考 | §5.4 — 各 figural task 都有 `{task}_utils.py`，**没有 figural-level shared 层**（因为各 figural task 没真重叠），跟 NPD/CR 决定建 `environmental/utils/` 形成对比；模板严格对照 mental_rotation |
| **P6 (b)**：task 之间不互相 import，shared 在 shared 位置 | §1.3 (不改 core/figural/scripts) + §5.2 ("不 cross-import；shared 抽到 `environmental/{constants.py, utils/}`") + §6.2 (Q2 决议明确 root-level layout) + §6.3 (preprocess 共享 phase-1 + per-task phase-2) |

→ 6 原则全部有 explicit 落点；如发现某条没满足，请告诉我具体哪一条 + 哪个章节缺。

---

## Audit 标注（本次 review 发现）

- ✅ §4.1-§4.5 内容跟当前代码 + 已 close 的 spec 一致
- ✅ §2 framework API 全部 verify 过当前代码
- ✅ §8 Q1-Q13 全部 closed（除 Q6 留 implementation prototype）
- ✅ 跨 file 一致性 check：tracker.md / tracker_interaction.md / tracker_demo_gen.md / tracker_diff_metrics.md 所有 `I-x` 旧编号已替换 `§4.x`；过时的 G1-G7 + Per-state FOV A/B/C 等已 close 内容全部清理
- ✅ 2026-05-14 重组 §10：8 phase (A→H) + 2 个 USER GATE + §10.0 工作纪律 + Mirror priority 表（mental_rotation > camera_relocalization > active_closure）+ 显式 Phase E doc deliverable + 显式 Phase F/G viz folder deliverable + FD-MC 推到 Phase G（USER GATE 2 之后）
- ✅ 2026-05-14 §1.2 file length 软化：不再 "≤400 行硬上限"，改为 responsibility cohesion 判断（trigger / anti-trigger）；§6.1 NPD file 行数估算移除
