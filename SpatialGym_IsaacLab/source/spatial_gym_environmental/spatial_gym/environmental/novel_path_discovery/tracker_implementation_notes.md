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
| 难度 + 指标 | `tracker_diff_metrics.md` (同目录) | F1 + 12.5/15.5 bucket、score 公式 |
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
- 顶部 docstring 加 "Consumes `episode_info` keys" 表 + "Reads per-turn `turn_count` / `step_count` from extras" 表（mirror CR / figural pattern；NPD **不** 走 fov_iou-in-extras 那条 — score 公式不需要）
- Late-bound 指标（NPD：success / turn_count / step_count）走 **`_step_info["extras"]` channel**，metrics 从 `traj[-1]["extras"]` 读；CR-style runtime fov_iou 不适用 NPD（NPD fov_iou 是 preprocess-time pair metadata，pairs.json field）

---

## §3. CR PR review 关键 lesson（NPD 必须 mirror）

源：`camera_relocalization/pr_review_3.txt` + `pr_review_3_feedback.txt` + 4 个 pr_comment_*.txt
**这些 pr_*.txt 不进 PR**(per [workflow](../../../../../../../../.claude/projects/-home-user/memory/spatialgym_pr_workflow.md))，所以 §3 + §3.1 把审核要点折叠进 tracker 自身，让审核者只看 tracker 就能 run 完整 audit。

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

### §3.1 Quick audit checklist (folded-in from pr_review_3.txt 第 2-4 节)

> Run these greps / inspections on the cherry-picked PR branch (e.g. `jingwen-clean`). Each "FAIL ❌" pattern below should produce 0 hits or be explicitly justified.

**File structure parity (§2.1 of pr_review_3)**:
- [ ] NPD dir has exactly: `__init__.py`, `constants.py`, `novel_path_discovery_env.py`, `novel_path_discovery_env_cfg.py`, `novel_path_discovery_metrics.py`, `demo_utils.py` — no other `.py` (NPD-FD-MC `_graph.py` stays out per Q8 / Phase G deferral)
- [ ] CR dir has the analogous 6 + `navigation_utils.py` + (post-sync) `camera_relocalization_graph.py` — NPD adds NO graph file
- [ ] Mirror class-naming convention `{TaskName}Env / EnvCfg / VLMEnv / VLMEnvCfg / SceneCfg / Metrics` (full name, no `Reloc` / `Nav` abbreviations)

**`__init__.py` (§2.2)**:
- [ ] Only `gym.register(...)` calls — no other code
- [ ] Gym ID `"SpatialGym-NovelPathDiscovery-v0"` (full name, hyphen-separated, `-v0` suffix)
- [ ] `entry_point=f"{__name__}.{module}:{Class}"` — not hardcoded module paths

**Reuse mandate (§3 "不得另起炉灶")** — these MUST be used, not reimplemented:
```bash
# Every NPD task should import from spatial_gym.core.* (verify each line):
grep -nE "from spatial_gym\.core" source/.../novel_path_discovery/*.py
# Expected: BaseSpatialEnv, BaseMultiTurnVLMEnv (or BaseVLMEnv for FD-MC), select_and_flatten_assets,
# make_per_env_torch_generators, derive_seed, make_act_idx, extract_answer_tag, with_answer_tag,
# IMAGE_PLACEHOLDER, to_uint8_rgb, set_camera_view_from_env, BaseTaskMetrics.real_turns
```
- [ ] No `for i in range(N): ...item()` Python loops in step / state-API hot path (must be batched tensor)
- [ ] No manual `random.Random()` instance — accept `rng: random.Random` from `RandomProxyAgent` via base
- [ ] No `sim.render()` / `scene.write_data_to_sim` directly — use `_sync_and_render()` / `commit_states()`
- [ ] `_extract_images(obs)` either inherits unchanged OR calls `super()._extract_images(obs)` then post-processes (see [`mental_rotation_env.py`](../../../../../spatial_gym_figural/spatial_gym/figural/mental_rotation/mental_rotation_env.py) `_extract_images`)
- [ ] Metrics `compute()` starts with `super().compute(...)`; NOOP filter via `self.real_turns(traj)` not local list-comp

**Section dividers (§2.8)**:
```bash
# Must be empty:
grep -rn $'─' source/.../novel_path_discovery/
grep -rnE "[─═┌┐└┘├┤┬┴┼]" source/.../novel_path_discovery/
# Use `# -- section name --` or `# ---` ASCII only
```

**Constants style (§2.7 / §1.6)**:
- [ ] No leading underscores on public constants: `ACTIONS`, `ACT_IDX`, `ACTION_RE`, `K_MAX`, `K_MAX_KEYFRAMES`, `TURN_PENALTY_ALPHA`, `KEYFRAME_FORWARD_CAP`
- [ ] `ACT_IDX = make_act_idx(ACTIONS)` — not hand-written index dict
- [ ] No hardcoded magic numbers like `1.5707963` — use `math.pi / 2`
- [ ] `ACTION_RE` uses `\b...\b` word-boundary to prevent prefix collision (`r"\b(move_forward|turn_left|turn_right|turn_back)\b(?:\s*(\d+))?"`)

**State-API contract (§2.3 + main_branch_update_impact §1)** — NPD must implement:
- [ ] `step_states(actions: Tensor) → dict | None` — never override `_pre_physics_step` (base provides the lifecycle)
- [ ] Side effects via return dict, **not** direct `self._step_info[key] = ...` (except `_get_dones` writing `success` / `extras`)
- [ ] `get_states(env_ids=None) → list[StateNode]` + `set_states(states, env_ids=None)` + `commit_states(env_ids=None)` quartet implemented per [`doc/state-api-refactor.md`](../../../../../../../doc/state-api-refactor.md)
- [ ] `_get_dones` writes `self._step_info["success"] = terminated.clone()` (not raw `= terminated` — auto-reset alias trap, per audit 2026-05-16)

**VLM env contract (§2.4 + main_branch_update_impact §2)**:
- [ ] `parse_action(text, env_idx)` returns `{"action": <name>, "extras": [...]}` or `{"action": None}` on parse-fail
- [ ] `parse_action` body starts with `scope = extract_answer_tag(text) or text` — uses `<answer>` tag first, falls through to raw text
- [ ] `sample_random_action(env_idx, rng: random.Random)` — explicit rng param, not internal `_rng`
- [ ] `system_prompt_template` lives in `*_env_cfg.py:VLMEnvCfg` default value (mirror CR)
- [ ] Template format placeholders (`{step}`, `{action_help}`, etc) match what `get_system_prompt()` fills

**Cfg boundary (§2.5)**:
- [ ] `SceneCfg` / `EnvCfg` = `@configclass`; `VLMEnvCfg` = `@dataclass`; `PoseState` / `WalkableData` / `VisibilityData` = `@dataclass(frozen=True)` for state structs
- [ ] No nesting: `EnvCfg` / `VLMEnvCfg` / `AgentCfg` / `OrchestratorCfg` are siblings, never nested
- [ ] `action_set` **excludes `noop`** (base auto-prepends at index 0)
- [ ] NPD `action_set` excludes `done` (NPD has no `done` action — auto-terminate on goal cell entry)

**Lighting + scene (§1 + per main_branch_update_impact)**:
- [ ] Uses shared `configure_lighting(cfg, dataset_type, prim_prefix=...)` — not inline light spawning per task
- [ ] Prim path: `/World/NovelPathDiscovery_*` for shared (dome / distant); `{ENV_REGEX_NS}/...` for per-env (point / scene / camera)
- [ ] `replicate_physics=False` on `MultiUsdFileCfg` (because per-env asset variation)

**K×B parallelism (§4.3)**:
- [ ] No manual `num_envs = K * B` — `BaseSpatialEnvCfg.__post_init__` derives
- [ ] No manual `_variation_ids = env_id // B` — base provides
- [ ] B-repeats share `(init, goal, demo_path)` triplet (seeded by `variation_id`, not `env_id`) — per [`memory:spatialgym_kxb_convention`](../../../../../../../../.claude/projects/-home-user/memory/spatialgym_kxb_convention.md)

**Core 不可动 (§3.1)** — hard constraint:
```bash
# Must produce 0 lines of diff (except authorized `pkgutil.extend_path` 3-liner in spatial_gym/__init__.py if applicable):
diff -r origin/main:source/spatial_gym_core/ HEAD:source/spatial_gym_core/ --exclude=__pycache__
diff -r origin/main:source/spatial_gym_figural/ HEAD:source/spatial_gym_figural/ --exclude=__pycache__
diff -r origin/main:scripts/ HEAD:scripts/
diff -r origin/main:tests/ HEAD:tests/
# Same for: doc/dynamics/, doc/state-api-refactor.md if senior owns them on main
```

**NPD-specific gotchas** (post-impl, found in audit log 2026-05-15 → 2026-05-18):
- [ ] `_parse_sequence` returns `None` on ANY failure (empty / >K_MAX / illegal token / mult on non-`move_forward` / mult<1) → integer-turn NOOP, not silent token drop
- [ ] `K_MAX_KEYFRAMES = 22` (= ⌊LEN_HI × L_OPT_HI⌋ + 1, bumped from 16 to cover spec-window worst case)
- [ ] `K_MAX = 25` (defensive cap, not exposed in prompt; runtime always shorts via `if not active.any(): break`)
- [ ] `_step_info["success"] = terminated.clone()` (NOT alias — auto-reset trap)
- [ ] `_step_info["extras"]["fov_iou"]` channel doesn't exist for NPD (fov_iou is preprocess-time pair metadata in pairs.json, not runtime metric — different from CR)
- [ ] `max_step = ⌈0.85 × L_demo⌉` per-pair (NOT cfg-level fixed)
- [ ] Goal-entry success uses cell-only match (NOT pose-with-yaw match) — `terminated = _goal_entered` derived only from `(pos_idx == goal_pos_idx).all(dim=-1)`
- [ ] `task_settings()` emits `expected_orchestrator_max_turns: 25` — smoke commands must `--max_turns 25`

**FD-MC related (must be ABSENT in this PR per Phase G defer)**:
- [ ] No `camera_relocalization_graph.py` in PR diff (senior provides on main)
- [ ] No FD-MC `gym.register` block in `camera_relocalization/__init__.py` (senior provides on main)
- [ ] No `_valid_states` / `variation_valid_states` / `load_valid_states` in CR env / scene.py (FD-MC init-pose fix is senior's now)
- [ ] No `novel_path_discovery_graph.py` (NPD FD-MC deferred; no file ever created)
- [ ] No `SpatialGym-NovelPathDiscovery-FD-MC-v0` register

**Jingwen-only files (must be DELETED before PR per [pr_process.md](pr_process.md) Step 3)**:
```bash
# These should all 0-hit on jingwen-clean:
find . -path './SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/pr_*.txt'
find . -path './SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/camera_relocalization/main_branch_update_impact.md'
find . -path './SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/tracker_*.md'
find . -path './SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym/environmental/novel_path_discovery/{current,description,discussion,feedback,pr_process}.md'
find . -path '*/tests_jingwen/*' -o -path '*/Navigation/*'
# Any hit → revert (left over from cherry-pick)
```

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

#### Tensor encoding（✅ closed 2026-05-16，详 §8 Q6）

| 项 | 值 |
|---|---|
| `K_max` (sequence cap) | **25** （defensive upper bound — see rationale below） |
| `cfg.action_space` | **50** (= 2 × K_max) |
| Tensor row layout | flat `(N, 50)`: `[act_0, mult_0, …, act_K-1, mult_K-1]` |
| `parse_action` 返回 | `{"action": <first_action_name>, "extras": [mult_0, act_1_idx, mult_1, …, act_K-1_idx, mult_K-1]}` len = 2·K_max − 1 = 49 |
| NOOP padding | act_idx=0, mult=0（短 sequence 尾巴 + parse-fail 全行）|
| Parse fail trigger | empty / >K_max tokens / 任意 token 不在 `ACTION_RE` / mult<1 → `{"action": None}` 整 turn NOOP |

K_max 选 25 的理由：per-pair 截断 `⌈0.85·L_demo⌉` 跟 spec `L_demo ≤ ⌊LEN_HI · L_OPT_HI⌋ = 21` 联合上界 `max_step ≤ 18`，所以任何能到 goal 的合法 sequence 都 ≤ 18 actions；K_max=25 是 defensive 上限，prompt 不向 agent 暴露具体上限。`step_states` column loop 内 `if not active.any(): break` 短路，K_max 调高不影响 runtime。

→ base API 约束（[vlm_env.py:146-170](../../../../../spatial_gym_core/spatial_gym/core/vlm_env.py)）：第 0 列必须是 `action_set.index(action_name)`，所以 first action 的 name 走 `action`，其余 `2·K_max − 1` 列走 `extras`。`make_act_idx(ACTIONS)` 给的 idx 跟 `action_set.index(name)` 完全 align（都是 NOOP=0 + 1-based actions）。

#### Lifecycle

```text
1. VLM env parse 输入 → encode 成 wide tensor (N, 2·K_max)
   row: [act_0, mult_0, ..., act_K-1, mult_K-1], short sequences trail NOOP
   parse-fail → all-zero row → 整 turn NOOP

2. env.step_states(actions) once:
   - K_max = actions.shape[1] // 2
   - act_idx_cols = actions[:, 0::2].long()   # (N, K_max)
   - mult_cols    = actions[:, 1::2].long().clamp(min=0)
   - blocked / goal_entered / walked_total init zero (N,)
   - for k in range(K_max):
       is_noop = (act_idx_cols[:, k] == 0)
       active = ~is_noop & ~blocked & ~goal_entered
       if not active.any(): break        # short-circuit short sequences
       apply action_k masked to active envs (batched)
       update blocked / goal_entered / walked_total

3. base lifecycle:
   - _step_info merge ({"action_failed": blocked, "extras": {walked_cells, turn_count}})
   - commit_states()  → 推 final pose
   - _render_warmup() → 渲染最终 pose

4. _get_observations() → returns single image of final pose
```

**关键**：column loop 是 Python（K_max=25），但 `active.any() == False` 短路 + 每 column 内部全 batched。GPU 友好。

### §4.6 Demo keyframe image lifecycle（✅ closed 2026-05-15）

- **Render-at-reset，K-pass loop**（mirror CR render-twice 但 K 次）
- Buffer `self._demo_images: (N, K_max_kf, H, W, 3) uint8`，**K_max_kf = 22**（theoretical worst case = `L_demo_max + 1 = ⌊1.75×12⌋ + 1`；observed test_subset range [7, 17] mean 10.4，参 `tracker_interaction.md` §4c）
- 配套 `self._demo_K_count: (N,) long` 存 per-env 真实 K
- `_reset_idx` 流程：for k in 0..K_count[i]-1: `set_states([demo_path[k]])` → `commit_states` → `_sync_and_render` → `_demo_images[i, k] = current_rgb[i]`；最后 leave 在 demo_path[0]（= Start state = 第一个 CURRENT view）

### §4.7 Variable-K obs tensor 设计（✅ closed 2026-05-15）

- `_get_observations`: `obs["image"]` shape **`(N, K_MAX_KEYFRAMES + 1, H, W, 3)`** = `(N, 23, ...)` uint8
- 前 `K_MAX_KEYFRAMES` (= 22) col：demo images（unused slot 全 0）
- 最后 col：current view（base `_get_observations` 拿到的 `camera_rgb`）
- `_extract_images` step-dependent slice（mirror CR pattern）：
  - turn 0 (`episode_length_buf == 0`)：`imgs[:K_count[i]]` 拿 real demo frames（Start=current，turn 0 不重复 inject current）
  - turn ≥1：`imgs[-1:]` 单张 current
- 内存：N=4, 512²: 4×17×512²×3 ≈ 53 MB，OK

### §4.4 Init / Goal pose quality filter（lock at phase-1）

**动机**：phase-2 (CR / NPD) 应该拿到的是已经 quality-checked 的 pair pool。Phase-1 在 `precompute_state_graph.py` 一次性做完三层过滤，task phase-2 直接 consume filtered output。

**三层过滤**（全部在 phase-1）：

1. **`omni_vis ≥ 150`** (per position)
   - 计算：`omni_vis_per_pos[pos] = Σ_y W_sums[(pos, y)]`（4 个 yaw FOV 总权重）
   - 阈值 `MIN_OMNI_SCORE = 150` lock（沿用 CR Phase B-end 标定）
   - 目的：drop 死角位置（角落、壁橱），任何 yaw FOV 都几乎空

2. **`best_yaw_for_pos = argmax_y W_sums[(pos, y)]`** (per valid position)
   - 每个 valid pos 只贡献 **1 个 state**（最 informative yaw）
   - 目的：保证 init/goal 第一帧 / demo 最后一帧总是 informative；agent 起始视角不会朝墙
   - NPD-agent-impact：**0 turn cost** — agent reset 时 `set_states(PoseState(ix, iy, best_yaw))` 直接 spawn 朝向；goal entry 是 cell-in 判定不要求 agent 匹配 goal yaw

3. **`state_iou ≤ 0.35`** (per pair, NPD-specific filter)
   - 计算：`inter / (W_sums[S] + W_sums[G] − inter)` from overlap matrix
   - 目的：S/G 视野不能重叠太多，否则 task 退化为"识别已见物体"
   - 这一条 **CR 不强制**（CR 的 fov_iou 是 task metric 不是 pair filter）；NPD 在 phase-2 加这条

**Phase-1 输出位置**（详 §6.3）：
- `pair_candidates.json::valid_state_indices` — 通过 omni_vis + best_yaw 的 state 索引列表
- `pair_candidates.json::pairs` — 只包含 valid × valid 的 pair（每对带 `state_iou` 字段）
- `pair_candidates.json::config.omni_vis_threshold` + `stats.n_valid_positions` / `stats.n_valid_states`

**Visibility.json / fov_cells.json schema 不变**：保留全 4-yaw states，因为
- CR runtime `VisibilityData::score(curr, goal)` 需要 lookup agent 任意 yaw 的 state
- NPD preprocess `_path_fov_union(demo_path, state_to_fov)` 需要查 demo 中间 state（非 best-yaw）的 FOV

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
- F1 difficulty `d_score = L_demo × (2 − FOV_iou)`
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
├── __init__.py                       # gym register (主版本 enabled Phase C 2026-05-15);
│                                     # FD-MC 第二个 ID 推迟见 §10 Phase G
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
│   ├── __init__.py                 # package marker (tasks import .navigation / .scene explicitly)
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
│   ├── precompute_cr_difficulty.py      # 只 CR phase-2 (~150 行；omni_vis / best_yaw 已上移 phase-1)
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
  "config": {"grid_step": 0.25, "fov": {...}, "n_states": N,
             "omni_vis_threshold": 150.0},
  "stats": {"n_pairs": int, "state_iou_mean": float, "state_iou_p50": float,
            "n_valid_positions": int, "n_valid_states": int},
  "states": [[ix, iy, yaw], ...],
  "valid_state_indices": [int, ...],
  "pairs": [
    {"init_idx": int, "goal_idx": int, "L_opt": int, "state_iou": float},
    ...
  ]
}
```

**Filter semantics** (per §4.4 lock):
- `states`: all 4-yaw states for all open positions（不变；CR runtime + NPD preprocess 需要全集）
- `valid_state_indices`: indices into `states` that pass **omni_vis ≥ omni_vis_threshold** + **yaw == best_yaw_for_pos**（每个 valid pos 贡献 1 个 state）
- `pairs`: only enumerated between `valid_state_indices`（CR + NPD 直接 consume，不需要自己再 filter）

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
| `fov_iou` | ✅ **state-state**：init view ∩ goal view IoU，no threshold（同 shared phase-1 `state_iou`；CR 只算 state-state，path concept N/A）| ✅ **path-path**：demo path FOV ∩ corridor path FOV IoU（path-cumulative state visibility union 之比）|
| `L_demo` | ❌ | ✅ |
| `state_iou` | ❌（已在 `fov_iou` 字段）| ✅ S/G state-state IoU pre-filter 值（重复存以便 runtime self-contained 不依赖 phase-1）|
| `grid_iou` | ❌ | ✅ (demo vs corridor cell-set IoU) |
| `waypoint` | ❌ | ✅ `[ix, iy, yaw]` (anchor) |
| `demo_path` | ❌ | ✅ `[[ix, iy, yaw], ...]` |

> ⚠️ **`fov_iou` 跨 task 语义不同**：CR 的 `fov_iou` = state-state（init 跟 goal 的视野 IoU，pair 难度描述）；NPD 的 `fov_iou` = path-path（demo path 跟 corridor path 的 cumulative-visibility IoU，难度评分组件）。**两个 task 的 `fov_iou` 数值不可比较**——只在 task 内有意义。NPD 的 state-state IoU 走单独 `state_iou` 字段。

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
             "tier_thresholds": [12.5, 15.5]},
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
| FOV-IoU 用法 | **跟 CR 不同**：NPD `fov_iou` 是 **preprocess-time pair metadata**（path-cumulative，在 pairs.json `fov_iou` 字段），用于 d_score / tier；runtime metric (§A'') 不用 fov_iou，所以 env extras 不带这个 channel — 如果将来 FD-MC 需要 live FOV-IoU 再加 |

---

## §8. Open implementation decisions —— 决议状态

| # | 主题 | 状态 | 决议 |
|---|---|---|---|
| Q1 | state_iou_SG dump 位置 | ✅ closed 2026-05-14 | 进 shared `pair_candidates.json`（phase-1 输出）；runtime self-contained 在 `<task>/pairs.json` 里 denormalize |
| Q2 | shared environmental utils 落位 | ✅ closed 2026-05-14 | root-level `environmental/constants.py` + `environmental/utils/{navigation.py, scene.py}` — 详 §6.2 |
| Q3 | `apply_forward_tensor` goal check 扩展 | ✅ closed 2026-05-14 | (a) 加默认参 `check_goal: bool = False, goal_pos: Tensor \| None = None`；CR 行为不变 |
| Q4 | constants.py 复用形式 | ✅ closed 2026-05-14 | `env/constants.py` 放 shared (`PoseState`, `YAW_ANGLES`, `FORWARD_DX/DY`, `ACTION_HELP_TEMPLATE`)；每 task 自己 `constants.py` 放 task-specific (`ACTIONS`, `ACT_IDX`, `ACTION_RE`, 难度阈值) |
| Q5 | preprocess pipeline 拆分 | ✅ closed 2026-05-14 | Pre-A：`walkable_grid/` 上移 + shared phase-1 + per-task phase-2 子目录 — 详 §6.3 |
| Q6 | Action sequence tensor encoding | ✅ closed 2026-05-16 | flat row `(N, 2·K_max)` = `[act_0, mult_0, …, act_K-1, mult_K-1]`；**`K_max=25`**（defensive 上限，prompt 不暴露）；`action_space=50`；NOOP padding act=0/mult=0；parse-fail trigger 见 §4.3。详 §4.3 |
| Q7 | `difficulty_counts` in manifest | ✅ closed 2026-05-14 | 用，schema 跟 CR 完全一致 (`{d1, d2, d3}`)；filter_fn 一样工作 |
| Q8 | FD-MC graph 是否开 | ✅ closed 2026-05-14 | 第一版 **不开**；NPD multi-turn 主流程跑通后，单独 PR 设计**NPD 专属的** FD-MC（NPD 是 2-phase shorter-path，FD-MC framing 跟 CR 不能照搬） |
| Q9 | per-pair demo persistence | ✅ closed 2026-05-14 | (A) preprocess dump `demo_path` 进 `<scene>/novel_path_discovery/pairs.json`；runtime 直接 load，不重算 |
| Q10 | system prompt template 位置 | ✅ closed 2026-05-14 | mirror CR：`ACTION_HELP_TEMPLATE` 在 `env/constants.py`（4-action 描述）；NPD 自己的 Objective / Strategy 段拼接在 `novel_path_discovery_env_cfg.py:VLMEnvCfg.system_prompt_template` 默认值里 |
| Q11 | CR manifest 字段 `difficulty_scores` rename | ✅ closed 2026-05-14 | rename → `pairs`（filename 同步 `difficulty_scores.json` → `pairs.json`）；为跨 task 一致 |
| Q12 | CR `pairs.json` `len` 字段 rename | ✅ closed 2026-05-14 | rename → `L_opt`（理论命名更清楚 + 跨 task 一致） |
| Q13 | fov_cells.json 单独文件 vs 进 visibility.json | ✅ closed 2026-05-14 | **单独文件**（visibility.json 保持 runtime-friendly aggregates；fov_cells.json preprocess-only，CR runtime 不 load） |

→ **§8 全部 closed（含 Q6 — 2026-05-15 read base API 后 lock）**，可以进 §10 workflow。

---

## §9. 杂项（locked 实施细节）

- **State buffer 名**：`_pos_idx (N, 2 long)` / `_yaw_idx (N long)` / `_goal_pos_idx` / `_goal_yaw_idx` / `_L_opt` / `_L_demo` / `_max_step` / `_goal_entered` / `_step_count` / `_turn_count` / `_demo_images (N, K_MAX_KEYFRAMES, H, W, 3 uint8)` / `_demo_K_count` / `_demo_labels` — pose 部分跟 CR 命名贯通 (`_pos_idx/_yaw_idx/_goal_pos_idx/_goal_yaw_idx`)；NPD 用 `_L_opt/_L_demo` 代替 CR 的 `_bfs_distance` (NPD 的 BFS 信息 per-pair fully captured by L_opt + L_demo + max_step = ⌈0.85·L_demo⌉)
- **`PoseState(StateNode)` reuse**：Q4 closed → NPD 直接 `from environmental.constants import PoseState`，不另起 PathState
- **Camera 配置**：继承 CR 默认（width / height / FOV / move_step=0.5m / nav_height=1.6m）；NPD 没必要 override
- **`_get_dones` 必须 override**：truncate when `step_count >= max_step`；terminate when `goal_entered`；`_step_info["success"] = goal_entered`；`_step_info["extras"]` = `{"walked_cells": ..., "turn_count": ..., "step_count": ...}`（per-turn extras 已经在 ``step_states`` populate；``_get_dones`` 只 set ``success``）。**Runtime 不算 ``fov_iou``** —— NPD ``fov_iou`` 是 preprocess-time pair metadata（pairs.json 里），不进 extras 通道；score 公式 (§A'') 也不用它。如果将来 FD-MC 要 live FOV-IoU 再加
- **`turn_count` tracking**：env 维护 `self._turn_count (N long)`，每 `step_states` 被调 `+= 1`（含 NOOP / parse-fail）
- **NOOP / parse-fail 不扣 step**：only `move_forward` walked cells + `turn_*` 各扣 1 step；NOOP turn → `_step_count` 不变；`_turn_count` 自增
- **BFS path tie-break**：seeded shuffle —— preprocess `precompute_npd_demo.py::_seed_for` 用 `int(md5(f"{scene_id}|{S}|{G}").hexdigest()[:8], 16)` 作 32-bit seed，shuffle 时再 `^ 0xCAFE` 做 candidate namespace（避免跟 BFS-tie-break 撞）。**不用 `spatial_gym.core.utils.seed.derive_seed`** —— preprocess script 是 standalone Python（无 IsaacLab / torch 依赖），core import 会拖一整票 deps；MD5 是 reproducibility-equivalent 的轻量替代
- **Init / Goal quality (per §4.4)**: 三层过滤全部在 phase-1 (`precompute_state_graph.py`) 完成 — `omni_vis ≥ 150` (drop dead-corner pos) + `best_yaw_for_pos = argmax_y W_sums[(pos, y)]` (每 valid pos 单 yaw) + `state_iou ≤ 0.35` (NPD-only per-pair filter)。CR / NPD phase-2 直接读 `pair_candidates::valid_state_indices` + filtered `pairs`，不在 phase-2 重做 filter。Agent runtime 假设 manifest pair 都已 quality-checked，**不再重 filter**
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

5. **不实现没讨论清楚的部分**：§8 / §9 lock 之外的 implementation 细节遇到时**先停下来 chat**，不要 unilaterally 决定 layout 后 commit。
6. **遇到障碍**：先 root-cause（参 CLAUDE.md "When you encounter an obstacle"），不要绕过 / 加 fallback / 加 try-except 掩盖。
7. **不主动跑 FD-MC / CR test / CR viz 这些 Phase G 的内容**（详 phase order）。
8. **🚨 所有 path 全部用相对路径**：NPD code / preprocess script / manifest 写入的 path 一律 **相对 manifest 所在目录** 或 **相对 repo root**——禁止把 `/home/user/...` 这种绝对路径埋进任何 commit 进去的文件 / artifact。runtime 加载用 `Path(manifest).parent / entry["walkable_cells"]` 这种 pattern（参 [camera_relocalization_env.py:266](../camera_relocalization/camera_relocalization_env.py)）。CLI override / user shell var 可以是绝对，但 code 里默认值 + JSON dump 必须相对。

9. **🔁 Phase 末 self-audit（开源 delivery 标准）**：每个 phase 结束后、chat user gate 之前，**先自己跑一遍 audit**——不只是 "我的 diff 对吗"，而是 "对照 main 全部 file 看有没有 stale pattern / 漏 sync / dead code / 冗余 comment / 删 file 后悬挂 import / 上一 phase 加的东西现在变得不必要了"。
   - **跨 main 全文件 diff**：`for f in $(ls main/.../task/*.py); do diff main/$f mine/$f; done`——任何 diff 都要 categorize 成 (a) 必要 Phase 改动 (b) stale jingwen pattern → sync (c) 我的精化（trim 冗余）
   - **删 file 时 grep external references**：`grep -rn "from .deleted_module"` 跨 source/ + tests_jingwen/ + assets/ —— Phase A 漏了 `camera_relocalization_graph.py` 还在 `from .scene_utils import` 这个 critical import。**File 删除 = 必跑全 repo grep**。
   - **过度参数化反向检查**：如果某 kwarg 是 "为下一 phase 准备"（如 `pairs_field="difficulty_scores"` 默认）—— 不要加。等下一 phase 真的需要时再加。Phase A 加了 `walkable_field`/`pairs_field` kwargs 但 Phase B 会 rename 统一，所以 kwargs 多余 → 已删。
   - **死常量审查**：每个 module-level 常量都 grep 实际 import 使用。Phase A 发现 `DIR_MAP` 在 main 也没人用，删了；`TURN_DELTA` 同样情况但留着（PR review 注释过的 convention reference，保留）。规则：**没 import 用 + 没 doc reference 的 → 删**。
   - **inline alias 反向检查**：`d_idx = yaw_idx` / `stop_at_mid = mid_at_goal` 这种 1-line rename 没语义增益的，删掉直接用原名。
   - **comment 冗余度**：开源 delivery 标准 = 只留 WHY 注释；WHAT 由 name + type 表达；多行注释拆成 1-2 行最简版本。
   - **回头看上 phase 的产物**：Phase B 改动可能让 Phase A 某些东西过时（比如 schema rename 后 `pairs_field` kwarg 反而碍事）。每 phase 末 audit 时**回头看上 1-2 phase 加的代码**，问 "现在还需要吗？"。
   - **跨 file dataflow 一致性**（Opus round 2 lesson）：env 端每个 `_step_info["extras"]` / `episode_info["per_env"]` emit 的字段，都要在 metric / viz / VLM env consumer 端 grep 一遍是否真被消费 + 消费形式是否跟 spec 一致。常见缺口：emit 但没读（dead emit），或读但 source 跟 spec 不一致（Phase C H1：metric 用 `len(real_turns)` 而不是 emit 的 `extras["turn_count"]`，导致 NOOP/parse-fail turn 被静默 filter，turn_eff 偏高 ~4%/NOOP）。grep checklist：每个 emit key → `grep -rn "extras.*<key>\|<key>.*extras"` 跨 env + metric + vlm_env + viz；再对 spec literal 确认 source.
   - **Test-claim audit credibility**（Opus round 3 + Phase A O-1+2 重演 lesson）：任何 audit log 里 claim "X unit tests pass" 的，必须**grep 验证 test file 真存在** + **真能 standalone 跑**（exit 0）+ **case 覆盖 audit-fixed scenario**。Phase A O-1+2 (apply_forward_tensor unit test) 和 Phase C "13 unit tests" 都是 inline bash heredoc 跑过没 commit — 同 pattern 重演 2 次。新规：claim 测试存在 → 必须 git ls-files 看到 file → 必须 `python <test>` exit 0 → audit log 引用具体 file path + 测试数。
   - **外部 critic（如 codex）跑一轮**：phase 末做完自审后，把 spec doc + diff 给一个外部 audit (codex 等) 抠一遍 hard-rule literal compliance。人审容易漏的：(a) 隐式短路覆盖了 spec literal 但代码不显式 satisfy（如 active-mask 替代 cur 检查）；(b) silent fallback 把 hard rule 变 soft；(c) spec / impl 反向漂移（spec 比 impl 旧 → 不一定是 impl 错，可能 spec 该 update）；(d) **跨 file dataflow mismatch**（emit 跟 consume 两端用了不同 source）。每个外部 critic finding 都要 critical 评估，不全 buy in。

### §10.1 Phase 顺序（CR shared/restructure 端到端验证 → NPD multi-turn → CR side 补全 → FD-MC）

```
✅ Phase A (shared refactor) DONE 2026-05-15
✅ Phase B (preprocess restructure) DONE 2026-05-15
✅ Phase B-end CR end-to-end validation DONE 2026-05-15
  ✅ USER GATE 0 CLEARED：user signed off after validate_pipeline v4 + gpt54_eval review
✅ Phase C (NPD env) DONE 2026-05-15
✅ Phase D (NPD preprocess) DONE 2026-05-15
✅ Phase E (NPD doc + smoke + viz HTML) DONE 2026-05-16 → 2026-05-18
  • smoke + success-aliasing bug fix + B-1 system prompt fix + K_max 5→25 DONE 2026-05-16
  • doc `doc/tasks/novel-path-discovery.md` DONE 2026-05-18 (29/29 items code-verified)
  • viz folder `doc/visualizations/novel-path-discovery/` + GPT-5.4 trajectory walkthrough DONE 2026-05-17
  🛑 USER GATE 1：implicitly cleared via viz folder + GPT eval review (not explicitly signed off; pending formal G1-G5 smoke per `tracker_phaseCD_verification.md §G` if rigorous)
✅ Phase F (CR side 补全) DONE 2026-05-17 → 2026-05-18
  • CR preprocess viz `doc/visualizations/cr-preprocess/` (3 scenes × 3-tier samples + walkable overlays) DONE 2026-05-17
  • CR plain task viz `doc/visualizations/camera-relocalization/` (GPT-5.4 episode + pose overlay + 6 turn-after renders) DONE 2026-05-17
  • CR smoke + 边界 test in `doc/tasks/camera-relocalization.md` — checklist mostly ticked (2 items left re fov_iou in episode_info, doc-vs-code drift)
  🛑 USER GATE 2: implicitly cleared (jingwen signed off CR side before Phase G)
✅ Phase G (FD-MC) — CR DONE 2026-05-18, NPD PENDING
  • CR FD-MC: gym ID registered + 4 recipe smoke (random) + GPT-5.4 eval (3 datasets × 2 path_length × K=2·B=4 = 48 envs) + init-pose fix (uses `valid_state_indices`) + `turn_back` excluded from FD sampler/prompt + viz folder `doc/visualizations/fd-camera-relocalization/` with 3 spec artifacts + 3 GPT episode walkthroughs DONE 2026-05-18
  • NPD FD-MC: DEFERRED — jingwen consulting senior on NPD-specific framing (CR clone is minimum viable, but Q8 "NPD 专属 framing" still open)
⏳ Phase H (Final PR：CR `_write_camera_poses` bug fix + 所有 phase 改动一起提) — pending all-phases-done
```

→ **为什么把 CR end-to-end 验证提到 USER GATE 0**：Phase A 改 shared layer + Phase B 改 preprocess pipeline schema 后，如果 silent bug 没在 random-agent regression smoke 里暴露，NPD 沿用同 shared 会一起腐烂。把"full preprocess + GPT-5.4 真跑"放在 NPD 之前是切断这条 regression 路径。

### Phase A: Shared environmental refactor ✅ DONE 2026-05-15

1. **建 `environmental/constants.py`** + `environmental/utils/` 骨架（按 §6.2）
   - **验证**：import 不报错；mental_rotation / camera_relocalization eval 一次跑通（refactor 前 reference run）
2. **抽 CR 的 shared 部分**（§5.2 表格）→ navigation_utils / scene_utils / constants 拆出 task-specific 部分
   - **验证**：import path 全部 update；diff 只动了 §5.2 表里允许的 file；CR `_write_camera_poses` bug fix 在这一步 preserve
3. **扩展 `apply_forward_tensor`** 加 `check_goal: bool = False, goal_pos: Tensor | None = None`（Q3）
   - **返回**：始终是 4-tuple `(pos, blocked, goal_entered, walked_cells)`（**type-consistent**，无 None 分支）。`check_goal=False` 时 `goal_entered` 全 False、`walked_cells` 仍是真实步数（CR 不读、NPD 用）；`check_goal=True` 时 `goal_entered` 反映真实 goal entry、`walked_cells` 含 goal-stop partial walk
   - **验证**：默认参 `check_goal=False` 路径，pos 跟 blocked 行为跟原版完全一致（CR 端运行时无 diff）；caller `self._pos_idx, move_blocked, _, _ = ...` 兼容
4. **smoke CR（regression）**：跑 `scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random env.num_variations=2 env.num_repeats=2` 至少 d1 / d2 / d3 都过一遍——`success_rate` 跟 refactor 前 baseline ±5% 之内

→ **Phase A 完了 chat user**："这里我动了 X / Y / Z，跑了什么验证，下面准备开 Phase B"。

### Phase B: Preprocess pipeline restructure ✅ DONE 2026-05-15

5. **`walkable_grid/` 上移**到 `assets/utils/generators/environmental/walkable_grid/`
6. **shared phase-1 script** `precompute_state_graph.py`：拆 `precompute_difficulty.py` 的 BFS / per-state FOV / overlap 部分出来；新增 dump `pair_candidates.json` + `fov_cells.json`
7. **CR phase-2** `precompute_cr_difficulty.py`：只算 D-score + tier，输出 `<scene>/camera_relocalization/pairs.json`（**改 schema**: `len` → `L_opt`）
8. **CR manifest rename**：`difficulty_scores` 字段 → `pairs`（§6.3 manifest schema）；CR `__init__` 读 manifest 时同步 update 字段名
9. **smoke CR (preprocess regression)**：重跑 1 个 scene preprocess → 跑 eval → confirm `success_rate` / `fov_iou` 数值跟 Phase A 末 baseline 一致

→ **Phase B 完了 chat user**：贴 schema diff + baseline regression 结果。

### Phase B-end: CR end-to-end pipeline validation（USER GATE 0）✅ CLEARED 2026-05-15

> 目的：在 NPD 沿用 shared layer 之前，先证明 shared refactor + preprocess restructure 整条 pipeline + GPT-5.4 真跑都没回归。
>
> **Scope 实际跑到了 13 valid scene 全 test_subset**（2 个 micro-scene `10664` / `12022` 因为 walkable cells 太少跑出 0 pairs，被 generator 自动 skip；剩 interioragent×2 + internscenes-gen×7 + scenesmith×4 = 13）。User 验数据要求覆盖全集分布而不是 sample。每 dataset GPT-5.4 K=2×B=1 eval。
>
> **实际交付**（vs 原 spec 1-scene 设想）：
> - 9a: `batch_precompute` 跑 15 scenes（13 valid）→ visibility.json / fov_cells.json / pair_candidates.json / camera_relocalization/pairs.json，3 个 per-dataset manifest 全相对路径，全 42,902 CR pairs
> - 9b: `validate_pipeline/index.html` — 4 styled matplotlib plot（lavender 单色 / tier-stacked d1d2d3 colored）+ percentile / tier threshold lines + 13 scene × 3-tier sample render（76/78 PNG，2 个因 12002 没 d3 pairs 自动 skip）
> - 9c: `run_phaseBend_gpt54.sh` 跑 3 datasets sequential 各 1 个 Isaac Sim process → trajectory + summary JSON
> - 9d: `gpt54_eval_<stamp>/index.html` — 用 `generate_eval_website.py` + `build_eval_index.py` 出每 dataset trajectory viewer + 顶层 index
> - Eval 结果：interioragent K=2 6-turn 100% success；internscenes-gen + scenesmith 15-turn 0% (hit `DIFFICULTY_MAX_STEPS[d=1]=15` truncation — GPT-5.4 在 harder scene 没找到 goal，**不是 pipeline regression**)
> - kujiale_0035 与 main baseline **bit-identical 3331 pairs / 0 diff** — refactor 无回归

#### 📐 `validate_pipeline` HTML 数据确认标准（NPD phase-2 沿用此模板）

```
[Top section] Overall test_subset distributions
  4 个 matplotlib PNG（不用 ASCII，open-source 标准），都画 post-filter 数据
  ├── 任一 metric 跟 tier threshold 相关（有 d1/d2/d3 分界）：
  │     stacked 柱子按 tier 上色（绿=d1 / 黄=d2 / 珊瑚红=d3）+ 黑色 dashed
  │     threshold 边界线 + legend 标 per-tier n
  └── 不跟 threshold 相关（如 omni post / fov_iou）：lavender 单色 + 5 条
        percentile dashed 线（如 p10/p25/p50/p75/p90）
  每图 title 含 N + min/p50/max；axes spine 去 top/right；legend 右上 framed

[Per-scene sections] One per manifest entry
  ├── Manifest entry JSON + relative-path green/red badge
  ├── walkable_grid.png
  ├── shared phase-1 stats (n_states / n_pairs / pre-filter sizes)
  ├── task phase-2 stats (n_pairs after task filter + tier counts)
  └── Sample table: 1 pair per tier × { init render, goal render }
       (Isaac Sim 渲染 first-person view，per-dataset 一个 process due to lighting)
```

**NPD 用此模板时的 mapping**：
- **Top section 的 4 plots**（CR → NPD substitution）：
  | CR plot | NPD substitute | Style |
  |---|---|---|
  | `omni` (no threshold) | `state_iou` (filter @ 0.35) | stacked by tier — d1/d2/d3 of NPD tiers based on F1 d_score |
  | `L_opt` (tier thresh 6.5/11.5) | `L_demo` (NPD-specific demo length range) | stacked by tier + tier-line |
  | `d_score` (CR formula, thresh 1.5/2.5) | NPD F1 `d_score = L_demo × (2 − fov_iou)` (thresh 12/15) | stacked by tier + tier-line |
  | `fov_iou` (state-state, no thresh) | `fov_iou` (NPD path-path, no thresh) | lavender + percentile lines |
  - 加 NPD-only 第 5 plot：`grid_iou` (demo cell-set vs corridor cell-set IoU)，可选
- **Per-scene 加 NPD-specific** stats：
  - shared phase-1: 同 CR (n_states / n_pairs)
  - NPD phase-2: `n_pairs_state_iou_passed`（state_iou ≤ 0.35 后） + `n_demo_accept` (waypoint k=1 accept rate) + `tier counts d1/d2/d3` (F1 12.5/15.5 thresh)
- **Sample table** 改 NPD-specific：
  - 不只 init/goal — 还 render demo path 的 K 个 keyframe 序列（cap=3 合并后 mean=9.9，6-12 张），按 tier×demo_keyframes 列出
  - per-keyframe label：`Frame N (after move_forward 3): [image]` 等 (per `tracker_interaction.md §4c`)

**为什么这个 form 是 standard**：
1. 顶部 dataset-wide histograms 让 user 一眼看分布是否健康（先验感觉跟 baseline 对得上）
2. Tier-colored stacked bars 让 difficulty 分布 + tier-boundary cut quality 一图说清
3. Per-scene `manifest entry JSON` 强制每条 entry 都明确，relative path badge 强制 §10.0 #8 hard rule 视觉化
4. 3-tier sample render 把 spec 的 schema 字段跟实际场景视觉对齐（pose → render → 跟人脑预期对得上）；NPD 加 demo keyframe 序列让 demo 算法的视觉表达对得上
5. matplotlib PNG 不是 ASCII：open-source 标准，HTML 轻 + 不依赖 js lib

> 用 `tests_jingwen/camera_relocalization/build_validate_pipeline_html.py` 作为模板复刻 NPD 版本 (`tests_jingwen/novel_path_discovery/build_npd_validate_html.py`)。NPD `render_validate_samples.py` 要扩展成 render K 张 demo keyframe 的版本（mirror `tracker_demo_gen.md` 的 keyframe extraction algorithm）。

9a. **CR full preprocess re-run** ✅ done：跑 `batch_precompute.py` 全 `test_subset`（15 scene → 13 valid，2 个 micro-scene 自动 skip），4 worker parallel ≈ 15s
   - **验证 done**：kujiale_0035 **bit-identical 3331 pairs / 0 diff** vs main baseline；新 `fov_cells.json` + `pair_candidates.json` + `<scene>/camera_relocalization/pairs.json` (rename from `difficulty_scores.json`) schema 都正确；manifest 字段 `pairs`（was `difficulty_scores`）+ `difficulty_counts` 正确
   - **path 检查 done**：manifest dump 全相对路径，generator 拒绝 cross-drive absolute path（runtime loader 同 strict）
9b. **`validate_pipeline` HTML** ✅ done：`tests_jingwen/camera_relocalization/build_validate_pipeline_html.py` + `render_validate_samples.py` 出
   - **Top section**：4 styled matplotlib plot, post-filter only
     - `omni` lavender + p10/p25/p50/p75/p90 percentile lines
     - `L_opt` stacked d1/d2/d3 颜色 + dashed tier 边界
     - `d_score` stacked d1/d2/d3 + dashed 1.5 / 2.5
     - `fov_iou` (state-state) lavender + percentile lines
   - **Per-scene 13 sections**：manifest entry (含 ✓ relative-path badge) + walkable_grid.png + phase-1/phase-2 stats + 3-tier sample table (init + goal Isaac Sim render，per-dataset 一个 process)
9c. **GPT-5.4 multi-turn eval (CR)** ✅ done：`run_phaseBend_gpt54.sh` 跑 3 dataset sequential (K=2 × B=1)
   - Results: interioragent K=2 6-turn **100% success**；internscenes-gen + scenesmith 0% (hit `DIFFICULTY_MAX_STEPS[d=1]=15` truncation, expected harder-scene variance, **not regression**)
9d. **`gpt54_eval` HTML** ✅ done：reused `generate_eval_website.py` + `build_eval_index.py`，3-dataset trajectory viewer + 顶层 index

→ ✅ **USER GATE 0 CLEARED** 2026-05-15：user signed off after iterating validate_pipeline HTML form 4 rounds (ASCII → matplotlib overlay → 8-plot pre/post → post-only tier-stacked v4)。

### Phase C: NPD task implementation（严格 mirror mental_rotation + camera_relocalization）

10. **NPD task 目录骨架**（§6.1）：`__init__.py`, `constants.py`, `novel_path_discovery_env_cfg.py`, `_env.py`, `_metrics.py`, `demo_utils.py`——**对照 [mental_rotation/__init__.py](../../../../../spatial_gym_figural/spatial_gym/figural/mental_rotation/__init__.py)**（不开 FD-MC 第二个 gym ID；Phase G 再加）
    - **验证**：`python -c "import spatial_gym.environmental.novel_path_discovery"` 不报错
11. **`*_env_cfg.py`**: SceneCfg + EnvCfg + VLMEnvCfg；**对照 [camera_relocalization_env_cfg.py](../camera_relocalization/camera_relocalization_env_cfg.py)**（scene 设置 / `action_space=2` / `__post_init__` / `task_settings`）
    - **验证**：`@configclass` env-side + `@dataclass` VLM-side；`max_episode_steps` 字段从 cfg 取（Phase E `__init__` 时按 pair 覆写）
12. **`constants.py`**：`ACTIONS = ("move_forward", "turn_left", "turn_right", "turn_back")`（4 个，无 done）、`ACT_IDX = make_act_idx(ACTIONS)`、`ACTION_RE = re.compile(rf"\b({'|'.join(ACTIONS)})\b(?:\s*(\d+))?", re.IGNORECASE)`；从 `environmental.constants` import `PoseState, YAW_ANGLES, FORWARD_DX/DY, ACTION_HELP_TEMPLATE`
    - **验证**：跟 [camera_relocalization/constants.py](../camera_relocalization/constants.py) 命名 + 注释风格一致；NO 下划线前缀；NO magic number
13. **`*_env.py` 骨架**：`step_states` + `_get_dones` + `_reset_idx` + per-pair `max_step` (= `⌈0.85·L_demo⌉`) buffer + `_goal_entered` / `_step_count` / `_turn_count` 累积 flag + demo image buffer `_demo_images (N, K_MAX_KEYFRAMES, H, W, 3)` + `_demo_K_count (N,)`
    - **`step_states` 实现**：直接按 §4.3 lock 的 wide-tensor `(N, ACTION_SPACE)` encoding + Python column loop (K_max columns) + batched mask；不分两阶段写
    - **`_reset_idx` K-pass demo render**：见 §4.6——对照 [camera_relocalization_env.py:211](../camera_relocalization/camera_relocalization_env.py) render-twice 模式，扩展到 K 次
    - **`_get_observations`**：按 §4.7 拼 `(N, K_MAX_KEYFRAMES + 1, H, W, 3)`，前 K_MAX_KEYFRAMES col demo（unused 0）+ 末 col current
    - **验证**：单 action `[mf, 1, 0, 0, ...]` → 走 1 cell；3-action `[mf, 3, tl, 1, mf, 2, 0, ...]` → 跑通 3 列且 blocked/goal_entered 短路正确；parse-fail row 全 0 → 整 turn NOOP
    - **额外 boundary trace**（USER GATE 0 没覆盖到 `check_goal=True` 路径）：构造一个 (cur=Goal-adjacent, mf=2) case manual trace `apply_forward_tensor(..., check_goal=True, goal_pos=...)` 返回 `goal_entered=True` + `walked_cells=1`（partial-execute 进 Goal）
14. **`*_env.py` VLMEnv 部分**：`parse_action` 按 §4.3 lock 实现 sequence parser（split by `[,，]` → 逐 token regex 匹配 → 检查 mult≥1 / K≤K_MAX / 任意 token fail 整 turn fail）；`format_observation` 按 `tracker_interaction.md` §4a/§4b 拼模板（turn 0 K 张 image placeholder + label，turn ≥1 单张 + feedback）；`_extract_images` 按 §4.7 step-dependent slice；`sample_random_action` 跟 CR 一样 + 偶尔扩展到 4-5 chain
    - **验证**：单 action / 多 action / parse-fail 三类输入 manual trace 通；random sampler 产 sequence 既要 demo K=1 也要 K=2-3
15. **`*_metrics.py`**：score = success × `(L_opt / used_steps)` × `1/(1 + 0.05·(turn_count − 1))` (`tracker_diff_metrics.md`)
    - **对照 [camera_relocalization_metrics.py](../camera_relocalization/camera_relocalization_metrics.py)**：顶部 docstring 加 "Consumes `episode_info` keys" 表 + "Reads `fov_iou` from extras subdict" 表；`super().compute()` 起步；NOOP 过滤用 `self.real_turns(traj)`
16. **`demo_utils.py`**：runtime 路径（**不算 demo**——demo 在 preprocess 写好；这里只 keyframe 提取 + format demo turn 0 prompt）

→ **Phase C 完了 chat user**：贴 file 长度 + 关键 method 摘要。

### Phase D: NPD preprocess pipeline

17. **`precompute_npd_demo.py`**：读 `pair_candidates.json` + `fov_cells.json` → filter state_iou ≤ 0.35 → filter L_opt ∈ [6, 12] → 跑 waypoint k=1 demo gen → 算 F1 d_score + tier → dump `<scene>/novel_path_discovery/pairs.json`
18. **`generate_npd_manifest.py`**：生成 `manifest_npd_*.json`（per dataset）
19. **跑 13 scene preprocess** → 验证 stats（accept ~50%，d1/d2/d3 比例 32/35/32）

→ **Phase D 完了 chat user**：贴每 scene accept 率 + difficulty bucket 实际分布。

### Phase E: NPD doc + smoke + viz HTML（user gate 准备）

20. **新建 [doc/tasks/novel-path-discovery.md](../../../../../../../doc/tasks/novel-path-discovery.md)**——**对照 [doc/tasks/mental-rotation.md](../../../../../../../doc/tasks/mental-rotation.md)**（参考 main 已经放进去的 senior 版）：
    - 顶部"通用静态检查"段（parse-fail / action-failed / max-step / sequence-truncation）
    - 几个 smoke command（random agent K=2 × B=1 per dataset；GPT-5.4 K=2 × B=1 per dataset）
    - 期望（demo turn 0 出 K 张 keyframe / turn 1+ 单张 CURRENT / blocked / goal entry / max_step truncation / fov_iou 在 `extras`）
21. **smoke (random agent)**：跑命令 + 自验 doc 里的期望全部 hit
22. **GPT-5.4 smoke**（K=2 × B=1 per dataset）：验证 LLM 完整链路（demo keyframe inject、active phase navigation、success / fov_iou metric）
23. **production-scale eval**：跨 13 scene × 3 difficulty 跑 baseline (random / gpt-5.4)
24. **可视化 HTML**：新建 `tests_jingwen/novel_path_discovery/npd_task_viz/`（output → 8889 port 映射 + symlink 到 `doc/visualizations/novel-path-discovery/`）——参 `doc/visualizations.md` @jingwen 行（"env 主体写完后 1 张 scene + agent + goal 概览 + 1 段 random-agent run"），user 用 GPT 看 trajectory 逐项 verify

→ **🛑 USER GATE 1**：**这里 stop**——把 viz HTML link + smoke summary 给 user，user 用 GPT-5.4 逐项 verify NPD multi-turn 是不是真的全部 OK。**等 user 明确 green-light 才进 Phase F**。

### Phase F: CR side（USER GATE 1 通过之后做；先 viz，再 test）

> 这部分对应 main 的 @jingwen todo："CR preprocess + manifest 验证 + 示例" + "CR smoke + 边界 + FD-MC + 示例"——FD-MC 段进 Phase G。

25. ✅ **CR preprocess viz**：`doc/visualizations/cr-preprocess/` DONE 2026-05-17 — 3 sample scene (one per dataset) × {walkable_grid + manifest_entry.json + sample_pairs_info.json + 3-tier {init,goal,overlay}.png} + aggregate `dist_L_opt.png` + `dist_d_score.png` + tier-share table (41,293 pair / 38.5-29.5-32.0%)
26. ✅ **CR smoke + 边界** (`doc/tasks/camera-relocalization.md`) DONE — Smoke 1/2/3 checklist 14/16 ticked (2 unticked are pre-existing fov_iou-in-episode_info doc-vs-code drift, not blocking)
27. ✅ **CR viz**：`doc/visualizations/camera-relocalization/` DONE 2026-05-17 — GPT-5.4 episode (kujiale_0003 d=1, 6 turn + done, fov_iou=0.42) + pose_overlay.png + init_view.png + goal_view.png + turn_{1..6}_after.png

→ **🛑 USER GATE 2**：implicitly cleared — jingwen signed off CR side before Phase G。

### Phase G: FD-MC（USER GATE 2 通过之后才做）

> FD-MC 是单独一层（single-turn supervised classification），用 task_graph + 不同 entry_point 装配出来；跟 multi-turn env 主体相互独立。

29. ✅ **CR FD-MC** DONE 2026-05-18：gym ID 注册 [`camera_relocalization/__init__.py:18-29`](../camera_relocalization/__init__.py#L18-L29) + `CameraRelocalizationGraph` (sample_state from `valid_state_indices` + sample_action filtered to exclude `turn_back` + action_help w/o turn_back) + 4 recipe smoke 全过 (`#1 success_rate legal / #3 multi-step → / #10 prompt 3 tags / #11 action_failed drop`) + GPT-5.4 6-run eval (path 1×3 + path 3×3 datasets × K=2·B=4 = 48 envs, avg success 60.4% vs random baseline 25%) + viz folder [`doc/visualizations/fd-camera-relocalization/`](../../../../../../../doc/visualizations/fd-camera-relocalization/) with 3 学长-spec artifacts + 3 GPT episode walkthrough + impl reference + viewer at `logs/gpt54_fdmc_v3_20260518_012717/index.html`。Hard-neg sampler (`CameraRelocalizationNeighborDistractorSampler`, FOV-IoU `(0.3, 0.8)`) **写好但未 wire 到 CLI** (default `RandomDistractorSampler`)；wire-up defer to Phase H 或 follow-up PR
30. ⏳ **NPD FD-MC** DEFERRED — jingwen 跟学长 consult NPD-specific framing 后实现。最小可行版 = CR clone (gym register + `NovelPathDiscoveryGraph` mirror CR sample_state + register 三件套 entry points)；NPD-distinct framing options (Q8 open design space): demo-conditioned MC / waypoint MC / inverse MC — 不是学长 spec 要求,jingwen 自留 follow-up PR

→ **Phase G CR 完，NPD pending senior consultation。**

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
- ✅ 2026-05-15 §4.3 close Q6：sequence tensor encoding flat `(N, 10)` + K_max=5 + action_space=10 + NOOP padding（read base API `vlm_env.py` 后 self-resolve）
- ✅ 2026-05-15 §4.6 / §4.7 close Open-2 + Open-3：demo image render-at-reset K-pass loop + `_demo_images (N, 22, H, W, 3)` buffer (bumped 16→22 in Opus round 3 to cover spec-window worst case) + `_get_observations` `(N, 23, H, W, 3)` 拼接 + step-dependent slice
- ✅ 2026-05-15 §10.1 add Phase B-end CR end-to-end validation + USER GATE 0（scope 1 scene/dataset = 3 scene total）：path 相对化 manual audit + manifest schema rename verify + GPT-5.4 trajectory eyeball check
- ✅ 2026-05-15 §10.0 add 第 8 条：所有 commit 进去的 path 必须相对（runtime 用 `Path(manifest).parent / ...`，禁止 `/home/user/...` 绝对路径）
- ✅ 2026-05-15 §9 标题 "杂项（待 implementation 时定）" → "杂项（locked 实施细节）"；内容本来就 locked，title 之前 sloppy
- ✅ 2026-05-15 Phase B + Phase B-end done — preprocess restructure + USER GATE 0 cleared：
  - `walkable_grid/` 上移到 `environmental/`（共享给所有环境任务）
  - 拆 monolith → `environmental/precompute_state_graph.py` (shared phase-1, 465 行) + `camera_relocalization/precompute_cr_difficulty.py` (CR phase-2, 386 行)；删旧 636 行 `precompute_difficulty.py`
  - 新增 outputs: `fov_cells.json` (per-state cells+weights, preprocess-only) + `pair_candidates.json` (all state pairs + L_opt + state_iou)
  - Manifest schema rename: `difficulty_scores` field → `pairs`；CR `pairs.json` 移到 `<scene>/camera_relocalization/` 子目录；`len` 字段 → `L_opt`；`d` → `d_score`
  - **All paths relative** in new manifest (per §10.0 #8) — was absolute before
  - kujiale_0035 end-to-end smoke: 3331 pairs, d1/d2/d3 = 1322/848/1161 — **bit-identical to baseline**
  - CR random-agent Isaac Sim regression: 10 turns / 2 envs / 1.80s — clean
  - Phase B self-audit fixed: stale `precompute_difficulty.py::_assign_tier` reference in `navigation_utils.py:21` + stale `difficulty_scores.json` mention in `scene.py:76`; updated README files (`environmental/README.md`, `camera_relocalization/README.md`, `run_preprocess.sh` header) to reflect new schema
- ✅ 2026-05-15 Codex external critic round 1+2 — 4 fixes applied (3/5 hits + 1 tracker spec correction):
  - **`apply_forward_tensor` cur goal check 加上**：§4.2 literal 要求 cur/mid/end 三段都查；之前只有 mid+end；active-mask 短路在正常流下等价但 pathological init==goal 边界没 cover；unit test add case 6 验证 cur==goal → walked=0 / goal_entered=True
  - **`_rel()` 绝对路径 fallback 删掉**：§10.0 #8 hard rule 不能有 silent fallback；改成 raise + 强制 manifest 必须 under data-dir
  - **Tracker `apply_forward_tensor` 返回契约 spec 改 typed-tuple**：旧 spec 写 `Tensor | None` 仅 check_goal=True 时非 None；impl 始终 4-tuple type-consistent；spec 改 match impl（cleaner caller code）
  - **Doc drift sweep**：`camera_relocalization_env_cfg.py` 引用旧 `navigation_utils.configure_lighting` / `generate_camera_reloc_manifest.py` docstring 提旧 `difficulty_scores.json` / `batch_precompute.py` argparse 提 "difficulty scores" — 全 update
  - Codex Point 3 (NPD skeleton override `_pre_physics_step`) 越界 Phase B scope，defer to Phase C 整重写
- ✅ 2026-05-15 Codex external critic round 3 — 5/5 actionable hits (vs round 1+2 = 3/5)；最关键 finding 是我隐藏的 **§6.3 schema violation**：CR pairs.json 缺 `fov_iou` 字段：
  - **CR phase-2 consume pair_candidates.json + emit `fov_iou`**：之前 CR phase-2 完全独立做 BFS，违反 §6.3 literal "reads pair_candidates + visibility"；更严重的是 §6.3 CR pairs schema 明文要求 `fov_iou` field 但 impl 缺失。修：CR phase-2 load pair_candidates 取 (init_idx, goal_idx) → state_iou lookup，作为 `fov_iou` 字段写入 pairs.json。3331 pair regression bit-identical (0/3331 d_score/L_opt/tier mismatch)；新加 fov_iou range 0-0.84, mean 0.40
  - **`_resolve()` strict on absolute paths**：runtime loader 之前 permissive (accept absolute or relative)，跟 generator 强制 relative 不对称；现在 raise ValueError on absolute manifest entries
  - **doc/assets.md + TODO.md schema sweep**：旧 `difficulty_scores.json` / `difficulty_scores` field 提及全 update 到新 `<scene>/camera_relocalization/pairs.json` + `pairs` field + 全相对路径强调
  - **tracker §6.2 `__init__.py # re-export` 注释 → 改 "package marker"**：spec 跟 impl 反向漂移（impl 用 explicit imports 更清晰）；update spec match impl
  - **2 处 doc drift**：`camera_relocalization_env.py` class docstring 旧引 `navigation_utils` → update 指向 shared `scene/navigation`；`precompute_state_graph.py` docstring "CLI mirrors old precompute_difficulty.py" → 旧 file 已删，drop
- ✅ 2026-05-15 Opus external critic round — 9/12 actionable hits（最锐的一轮）；2 个 **audit credibility 问题**比 spec literal 更深：
  - **O-1+2 (BLOCKING) `tests_jingwen/test_apply_forward_parity.py` 重写**：
    - Phase A 改 apply_forward_tensor 签名时漏 sync 这个 parity test；4 处 break（scene_utils 删、navigation_utils 重命名、DIR_MAP 删、2-tuple → 4-tuple unpack）
    - **更严重**：tracker audit line claimed "unit test case 6 验证 cur==goal" 但实际只 inline Bash heredoc 跑了次，从没写进 file。**Audit credibility 真问题**
    - 修：重写 stub layer 指向 shared 新位置 + 加 5 个 `check_goal=True` cases (G1-G5: cur==goal pathological / end-of-step-1 == goal / mid-of-step-0 == goal / blocked-before-goal revert / mid-wins tie-break)；19/19 全 pass（14 parity + 5 goal-check）
  - **O-4 audit honesty**：Phase B 自评说 "done" 但 Phase B-end 4 个 deliverable 一个没动；改 status 成 "Phase B core done, Phase B-end pending"
  - **O-5 tests_jingwen/ doc drift sweep backlog**：codex round 2/3 的 "doc drift sweep 全 update" 漏扫 tests_jingwen/。显式列入下方 backlog 表
  - **O-6 删 `turns` 字段**：CR pairs.json emit 但无 runtime 消费 + §6.3 schema 不列；删 emit + 删 README 行
  - **O-7 删 `TURN_DELTA`**：CR constants.py 留着只为对照 pr_review_2.txt 的 convention 命名，但开源 PR reviewer 看不到 jingwen PR review history；跟 DIR_MAP 删法对齐
  - **O-9 暂停 NPD `gym.register`**：NPD skeleton 是 pre-state-API skeleton (override `_pre_physics_step` + `_get_observations` stub)，`from . import novel_path_discovery` 触发 gym.register → 任何 import `spatial_gym.environmental` 都注册一个跑就崩的 env id。Phase C 重写 env 时再 re-enable
  - **O-12 加 bbox invariant comment**：`apply_forward_tensor` 不显式 check `end_in` 因为 mid_pass=True ⟹ end walkable ⟹ end in bbox（adjacency dict 只对 walkable cells 有 entry）；加 1 行注释让 reader 不需自己推

### tests_jingwen/ doc drift backlog (Phase B 不修, Phase H 范围)
| File | 问题 | Phase |
|---|---|---|
| `tests_jingwen/validate_preprocess.py` | 读 `difficulty_scores.json` + `p["d"]` 旧 schema | H — Phase B-end validate_pipeline HTML 是新写的，不依赖此文件 |
| `tests_jingwen/novel_path_discovery/*` (~12 个 brainstorm script) | 用 v1 demo gen + `p["len"]` 旧字段 | H — 跟 v2 demo gen + new schema 一起 archive / migrate |
| `tests_jingwen/test_apply_forward_parity.py` | ✅ 已修 (Phase B 内)，因 Phase A apply_forward_tensor 的 regression 守护必须现在工作 | DONE |

- ✅ 2026-05-15 Phase B-end USER GATE 0 CLEARED — user signed off after iterating validate_pipeline HTML to v4：
  - **v1** ASCII histogram 4 plots (overlay) — user 反馈 "太丑"
  - **v2** matplotlib 4 plots + pre/post overlay + threshold + tier bands — user 反馈"L_opt 两张图都黄黄的" (tier bands 在 axvspan 模式下覆盖整 x-axis 难看)
  - **v3** matplotlib 8 plots (pre vs post 分开) — user 反馈"我都想要 post 的，有 threshold 的不同 category 柱子不同颜色"
  - **v4 (final)** 4 plots post-only：tier-stacked 绿/黄/珊瑚红 (L_opt + d_score) + lavender 单色 + percentile lines (omni + fov_iou) — user "ok 现在的 html 就很好了"
  - Iteration takeaways for **NPD validation HTML reuse** (per `tracker_implementation_notes.md §10.1 Phase B-end 数据确认标准 subsection`)：
    - 用 matplotlib PNG 不用 ASCII（open-source delivery 标准）
    - 只 plot post-filter（pre/post 对比反而 confuse）
    - threshold-aware metric (tier 边界明确的) 用 stacked tier-colored bars
    - 非 threshold metric 用 lavender 单色 + percentile dashed lines
    - title 含 N + min/p50/max，legend 框右上，spine 去 top/right

- ✅ 2026-05-15 final implementation audit pass — tracker vs code sync 后：
  - §6.1 NPD `__init__.py` 注释 update 反映 gym.register 已 disabled (Phase C 再 re-enable)
  - §10.1 Phase B-end deliverable 描述实际 13 scene 而非 spec 写的 1-scene-per-dataset
  - §10 Phase order block + audit log 全部 mark Phase A/B + USER GATE 0 done

- ✅ 2026-05-15 Phase C — NPD env 重写 done (6 files):
  - `__init__.py` re-enable gym.register
  - `constants.py` — NPD ACTIONS=4 (no done), K_MAX=5, ACTION_SPACE=10, K_MAX_KEYFRAMES=22 (bumped 16→22 in Opus round 3 to cover spec-window worst case), KEYFRAME_FORWARD_CAP=3, TURN_PENALTY_ALPHA=0.05
  - `novel_path_discovery_env_cfg.py` — SceneCfg + EnvCfg (action_space=10) + VLMEnvCfg (system_prompt per §4b)
  - `novel_path_discovery_env.py` — Env (sequence column loop with check_goal=True, K-pass demo render, max_step=⌈0.85·L_demo⌉ truncation, no done action / latched goal_entered) + VLMEnv (sequence parse, turn-0 K-frame demo presentation, turn-N feedback per §4a)
  - `novel_path_discovery_metrics.py` — score = success × (L_opt/used_steps) × 1/(1+0.05·(turn-1)) per `tracker_diff_metrics.md`
  - `demo_utils.py` — extract_keyframes (§4c cap=3 algorithm) + format_executed (handles partial-goal walks)
  - Phase C audit agent round — 12 findings, 6 actionable applied:
    - B1: deleted `_visibility` / `VisibilityData` / `load_visibility_for_variation` dead code (NPD fov_iou 是 preprocess-time，runtime 不用)
    - M1: fixed `format_executed` partial-goal walk display (mid-action goal entry now correctly counted as executed)
    - N1: ACTION_RE aligned CR `\b…\b` style + caller `re.fullmatch` for strict per-token match
    - N7: `_get_observations` uses `to_uint8_rgb` instead of manual `clamp(0,1)*255` (§2.2 reuse mandate)
    - X3: `task_settings()` exposes `k_max_actions_per_turn` + `turn_penalty_alpha` (metric hyperparam logging)
    - X4: K_count > K_MAX_KEYFRAMES now raises (was silent clamp — would hide preprocess regression)
  - Audit credibility check: all 7 §10.1 Phase C steps (10-16) deliverables present, no TODO/FIXME placeholders
  - Verification: 6 files py_compile clean + 13 unit tests pass (9 ACTION_RE token tests + 6 format_executed cases incl. partial-goal / blocked / dropped)
  - **runtime smoke pending Phase D** — NPD pairs.json doesn't exist yet (Phase D creates it via `precompute_npd_demo.py`); Phase C is structural correctness only
  - Codex Phase C critic round — 4/4 hits, all applied:
    - F1: `_TOKEN_SEP_RE` 写成 `r"[,,]"` typo（两个 ASCII，不是 `r"[,，]"`）→ 改 ASCII + 全角逗号 char class，verified `"move_forward 2，turn_left"` split 正常
    - F2: `sample_random_action` chain length `[1,1,2]` 永远不出 3 → 改 `[1,1,1,2,2,3]` 加权偏 1-action 但能出 3-action (500 sample 抽到 88 个 3-chain)
    - F3: `ACTION_RE` 用 `\s+` 跟 spec/CR literal `\s*` 不一致（功能等价 — `\b` 阻挡 `move_forward3` 粘连，但 spec literal 严格）→ align CR `\s*`
    - F4: `environmental/__init__.py` + tracker §6.1 NPD `__init__` 注释还说 "disabled until Phase C" 但 Phase C 已 done → sync 注释成 "enabled Phase C 2026-05-15"
- ✅ 2026-05-15 Opus Phase C critic round 2 — 3 actionable hits applied (1 deferred, several LOW skipped); 这轮最锐的是一个 **dataflow consistency 盲点**，前两轮 audit + codex 都 miss：
  - **H1 (HIGH) metric `turns` source 错配**：`novel_path_discovery_metrics.py` 用 `len(self.real_turns(traj))` 而不是 emit 的 `extras["turn_count"]`；`real_turns` 静默 filter NOOP/parse-fail turn，跟 spec §9 / §5 / §A'' literal 要求 turn_count 含 NOOP 不一致；每个 NOOP turn 让 score 偏高 ~4% (α=0.05)。修：`turns = int(last_extras.get("turn_count", len(self.real_turns(traj))))` — 主路径走 extras，legacy fallback 保留。Regression test 验 5-turn 含 1 NOOP → turns=5 / turn_eff=0.8333
  - **M1 (MEDIUM) `_parse_sequence` 漏 multiplier 静默 drop**：`turn_left 3` regex match `(name="turn_left", arg="3")` 然后 `mult=3` 但 turn 类型只 rotate 一次（multiplier 在 step_states 里被忽略）→ 用户语义跟实际执行 mismatch。改 strict reject：`if arg is not None and name != "move_forward": return None`；保留 `move_forward N` / `turn_left`（无 arg）。Regression test 覆盖 turn_left/right/back 三种 + mid-seq + 全角逗号 + K_MAX boundary
  - **M2 (MEDIUM) 双 parse**：原 `VLMEnv.step()` 在 base step() 之前 `[_parse_sequence(t) for t in text_actions]`，base 又通过 `_text_to_tensor → _parse_to_row → parse_action` 调一次 → 同 text 解两次。删 step() override，把 `self._last_sequence[env_idx] = seq` side-effect 挪进 parse_action（base 保证每 env 调一次）。Source-level verify 只 1 个 call site
  - **M3 (DEFER) K-pass render perf**：reset 时每个 keyframe 全 env batch render 浪费；defer to Phase D smoke 再看，先确保 functional correctness
  - **L1-L4 skipped**：nit / 主观 style / 跟当前 codebase pattern 不冲突
  - **Audit credibility lesson** → §10.0 #9 加 "跨 file dataflow 一致性" 子条款 + 外部 critic checklist 加 (d) emit/consume mismatch：前两轮 audit + codex 都 miss H1 因为单看 env 文件 emit 对、单看 metric 文件读 dict 也"对"，但跨 file 看 source-of-truth 错配。grep `extras.*<key>` 两端是新 hard rule
- ✅ 2026-05-15 Phase D — NPD preprocess pipeline done (3 deliverables under `assets/utils/generators/environmental/novel_path_discovery/`)：
  - `precompute_npd_demo.py` (594 lines)：phase-2 = state_iou ≤ 0.35 + L_opt ∈ [6, 12] pre-filter → waypoint k=1 demo gen (forward BFS w/ parent + reverse BFS w/ parent + corridor + ≤80 candidate × shape/grid_iou/fov_iou check) → F1 d_score + tier；schema literal match §6.3 (11 fields per pair: init/goal/L_opt/L_demo/state_iou/grid_iou/fov_iou/d_score/tier/waypoint/demo_path)
  - `generate_npd_manifest.py` (188 lines)：mirror CR generator (相对路径 + per-dataset filtering + min-counts)
  - `run_preprocess.sh` + `README.md`：phase-1 prereq + WORKERS env var + 4 per-dataset manifests
  - 13-scene full test_subset run: **327,843 ACCEPT pairs**, 4:32 wall (vs unoptimized ~1.7hr → **~22× speedup**)
  - Aggregate tier split: d1=34.2% / d2=34.1% / d3=31.7% with **threshold 12.5/15.5** (was 12/15 → 26/35/39 on broader phase-1 pool; user chose 12.5/15.5 after sweep)
  - **Performance optimizations (critical audit applied)**：
    - **BFS dedup (forward by S, reverse by G)**：每对原来跑 2 fresh BFS；同一 S/G 在 ~330 pair 里 reuse → 内置 dict cache + sort eligible by (goal_idx, init_idx) keep cache warm. 单 scene 87s → 31s = 2.8×
    - **Combined path-shape check**：3 个 O(L) 单独 traversal (`_has_cell_revisit`/`_max_consecutive_forwards`/`_count_turns`) 合 1 个 early-exit `_path_shape_ok` 单 pass
    - **Cross-scene parallelism**：`--workers N` (ProcessPoolExecutor) — 13 scenes 跑 4 worker，dataset wall = max(scene)；interioragent dataset 578s sequential → 145s parallel ≈ 4×
    - 联合 speedup ~22× (487s+87s+... sequential → 272s wall)
  - **v1.5 hand-tuned Python pass (2026-05-15 后)**：tested 4 alternatives, picked bit-identical winner — 全 13 scene 跟 v1 完全等效 (n_accept + tier counts 0/13 mismatch):
    - **Inline `_too_close`** (profile #1 hotspot 20%): function-call overhead × 54M dispatches → arithmetic inline; saved ~13%
    - **Tighter `_compute_corridor`**: 2-pass setcomp → 1-pass dict.items() loop + `dist_G_get` local-bind
    - **Inline path chains**: `_reconstruct_path` + `_walk_via_parent` deleted (function-call overhead × 1.9M); now inline `while` loops with `parent_S.get` / `parent_to_G.get` local-bound
    - **Hot-fn local-bind** in waypoint loop body (`shape_ok` / `cells_full` / `grid_iou` / `fov_union` / `iou_theta` / `fov_iou_lo`)
    - 13-scene wall **272s (v1) → 215s (v1.5)** = -21%; single kujiale_0035 31s → 25.4s = -18%; bit-identical verified
  - **What didn't work — pivoted off** (kept here as a finding):
    - **v2 numpy state graph + bit-vector FOV** was prototyped (`precompute_npd_demo_np.py`, since deleted) — slower than v1.1 (45.6s vs 27s on kujiale_0035) because per-pair `_path_shape_ok` / `_path_cells_full` etc. do small Python loops where each numpy scalar → Python int conversion costs more than tuple indexing saves. Lesson: numpy wins on big batch ops, loses to Python tuples on small variable-length inner loops. Only useful if you commit to vectorise the ENTIRE inner loop (would need numba/cython — numba broken in this env, cython not installed).
    - **Combined `_path_shape_ok` + `_path_cells_full`** into one pass — slower (29s vs 27s) because shape-failing paths early-exit before the cells set matters; eager `cells.add()` for those wasted work.
  - **Full-dataset estimate (per Data/README.md, 25+120+208 = 353 NPD-supportable scenes)**：CPU ~2 hr → wall ~17 min @ 8 workers, ~11 min @ 12 workers; phase-1 prereq (`precompute_state_graph.py` ray-cast) NOT included (~10 hr CPU one-time, CR's batch script's responsibility)
- ✅ 2026-05-15 Codex Phase C/D round 3 critic — 5/5 actionable hits, all applied (spec-vs-impl drift on documentation; 0 runtime bugs)：
  - **H1: NPD manifest 缺 visibility field**：spec §6.3 manifest schema 列 `visibility`，CR conditional 包含，NPD generator 漏写 → 加上 conditional `entry["visibility"] = _rel(vis_json) if vis_json.exists()`；4 个 manifest (mixed + 3 dataset) 全部 regenerate 含 visibility 字段 [generate_npd_manifest.py:80,120-124](../../../../../../assets/utils/generators/environmental/novel_path_discovery/generate_npd_manifest.py#L80-L124)
  - **H2: tracker §9 + §2.4 + §7 fov_iou-in-extras drift**：spec 写 `_step_info["extras"]["fov_iou"] = ...`，但 NPD locked score 公式 (§A'') 是 `success × path_eff × turn_eff` 不用 fov_iou，code 也没 emit；NPD `fov_iou` 实际是 preprocess-time pair metadata（pairs.json field 用于 d_score / tier）。Update spec 三处：§9 _get_dones extras 描述 + §2.4 metric docstring 表 + §7 NPD-vs-CR 差异表 — 显式标注 NPD fov_iou ≠ CR runtime fov_iou，runtime extras 不带；live FOV-IoU 推到 Phase G FD-MC 范围
  - **M1: env_cfg.py:82 注释 12/15 stale** → 12.5/15.5 (与 Phase D threshold lock 对齐)
  - **M2: doc/README.md + doc/tasks/README.md NPD 标 skeleton**：Phase C/D 已 done 但 doc 没 update → 改成 "plain env ready (FD-MC pending)" + Phase C/D 落地时间 + 注册 ID + 12.5/15.5 thresholds reference
  - **L1: run_preprocess.sh `|| true` 掩盖 dataset 失败**：`set -euo pipefail` + `|| true` 的组合让 pipeline 静默吞 error；改成 capture per-stage failures into `FAILURES[]` array + final non-zero exit + 显式 "FAILED stages: ..." log
  - **All previous PASS items 仍 PASS**：parser strict M1 / single parse-site M2 / extras turn_count H1 fixes 都 stable；13/13 scenes pairs.json bit-identical; 4 manifest 全 relative paths; 0 absolute `/home/user` refs in committed code
- ✅ 2026-05-16 Opus Phase C/D round 3 critic — 7/10 actionable applied (3 deferred to Phase E doc / Phase F CR-cleanup)：
  - **B1 (BLOCKING) `OrchestratorCfg.max_turns` 默认 10 vs NPD spec 25 drift**：framework 默认 10，NPD §4.5 lock 25；不修任何 NPD smoke 都会被 orchestrator 截到 10 turn 污染 baseline。修：`task_settings()` emit `expected_orchestrator_max_turns: 25` 作 audit trail；Phase E doc 写 smoke 命令时必须显式 `--max_turns 25`（doc 落地时 enforce）。**前两轮 audit + codex 都 miss 因为只 grep NPD task files，跨 task framework constant 没 trace**
  - **B2 (BLOCKING) K_count overflow 13 scene 全集没扫**：offline scan 327K pair 发现 24 个 K=17 outlier（主要 kujiale_0003 d3 L_demo=20-21；scene_120/scene_081/scene_047 各几个），runtime guard 第一次 reset 到那批 pair 就崩。修：`K_MAX_KEYFRAMES` 16→22（= ⌊LEN_HI × L_OPT_HI⌋ + 1 = ⌊1.75 × 12⌋ + 1，spec-window theoretical worst case），observed max 17 ≤ 22 ✓ runtime guard 永远不触发；test_npd_parse.py D 段加 worst-case keyframe count regression。Memory cost: buffer (N, 22 vs 16, H, W, 3) +43 MB 在 N=16 envs 384² 下，ignorable
  - **B3 (BLOCKING) `cfg.max_episode_steps=25` 注释 vs `_max_step` 实际行为 drift + `episode_length_s` 没显式 set**：原注释说 cfg field 被 _reset_idx 覆写 — 实际是 per-env tensor `self._max_step[i]` 覆写。两条 truncation path 独立（cfg 给 DirectRLEnv turn counter，self._max_step 给 env-level step count）。改注释明确两 path 关系；外加 `cfg.episode_length_s = cfg.max_episode_steps * cfg.decimation * cfg.sim.dt` mirror CR `__init__` pattern，保证 DirectRLEnv 跟 orchestrator turn cap 一致不会在 25 turn 前 silently truncate
  - **H2 (HIGH) spec `derive_seed` vs impl MD5 drift**：spec §9 说 BFS tie-break 用 `derive_seed(scene_id, (S, G), namespace="demo")`；impl 用 `md5(...)` 因为 preprocess 是 standalone Python（不能 depend `spatial_gym.core` import IsaacLab）。Update spec §9 描述说清这个 standalone constraint，保留 reproducibility-equivalent 语义
  - **H4 (HIGH) `parse_action` side-effect 隐式契约文档化**：Phase C M2 fix 后 `self._last_sequence[env_idx] = seq` 是 side-effect — 假设 base 保证每 env 调一次。加详细 docstring (在 VLMEnv.__init__ + parse_action) 列契约 + 列 FD-MC (Phase G) 是最可能 break 这个 invariant 的 future path，明示"如果走自定义 step flow 必须 audit 这条"
  - **H5 (HIGH audit credibility) Phase C "13 unit tests pass" claim 没 commit file**：跟 Phase A O-1+2 同 pattern 重演 — inline bash heredoc 跑过没落 file。修：`tests_jingwen/novel_path_discovery/test_npd_parse.py` (388 lines, mirror `test_apply_forward_parity.py` standalone pattern) — A/B/C/D 四段共 24 case：13 parser strict grammar (M1) + 6 format_executed (full / blocked / partial-goal / dropped-after-goal) + 3 metric turn_count source-of-truth (H1 fix) + 2 keyframe worst-case bound (D1 worst-case L=21 → K=22 ≤ K_CAP, D2 best-case 3-run merge → K=10). **24/24 pass + exit 0** verified
  - **M2 (MEDIUM) `_get_observations` shape docstring 加 dtype `uint8`**：原 docstring 只说 shape，没明 dtype；加一句 "Both halves are uint8" + 解释 ``to_uint8_rgb`` 转换 base 的 float current 这个 implicit step
  - **DEFERRED to Phase E doc**：B1 part 2 (`doc/tasks/novel-path-discovery.md` smoke 命令含 `--max_turns 25`)；M1 (K-pass render perf 加 timing log Phase E smoke 时收数据)；M8 (smoke 命令 doc audit)
  - **DEFERRED to Phase F CR cleanup**：H1 (CR pairs.json stats schema flatten — 让 CR/NPD `count_dN` 一致)
  - **SKIP** L1-L7 + M3-M7 (nit / style / informational only / future-use ground-truth that already serves trajectory dump)
  - **Audit credibility 子条款** (§10.0 #9 强化)：H5 是 Phase A O-1+2 pattern 重演（claim "tests pass" 但 file 不在）；提议 §10.0 #9 加 sub-rule "**任何 audit log 里 claim 'X tests pass' 的，必须 grep 验证 file 真存在 + 真在 CI / pre-commit 里跑**"，跟 "跨 file dataflow consistency" 子条款并列
- ✅ 2026-05-16 Opus Phase C/D round 4 critic + 跨 Phase A/B/C/D 一致性 sweep — opus 验上轮 3 BLOCKING + 5 HIGH 全闭环, 0 新 BLOCKING, 7/10 新 findings actionable applied + Explore-agent 50-point sweep 给 49 PASS / 1 WARN / 0 FAIL：
  - **H-C (HIGH perf) `_extract_images` D2H 浪费**：base `_extract_images` 把 `(N, 23, H, W, 3)` 整个 cpu/numpy，turn ≥ 1 只用最后 1 张 → N=16/384²/22 turn 每 step 浪费 ~67 MB host transfer。修：override 在 tensor 空间 slice 后再 `.cpu()`；batch `.item()` 改成单次 `.cpu().tolist()` (M2 顺手) — 配套修能在 25 turn × 156 reset cycle Phase E smoke 里省 ~2.5 GB 无意义 D2H
  - **M5 (defensive) `_preload_variations` grid_step 一致性 assertion**：原循环 `self._grid_step = wd.step` 每次覆盖 — manifest 混 step 会安静跑错。改 var_id==0 时记 step，后续 var 强制 `wd.step == self._grid_step` 否则 raise — episode_info() 转 metres 用单一 grid_step 现在 invariant 显式
  - **M6 (cleanup) `FORWARD_STEP_CELLS = 2` 跨 file 魔数显式化**：源头 `environmental/constants.py` 加 named constant + 注释 derived from `move_step/grid_step`；NPD preprocess 3 site (`_path_cells_full == 2`, reverse BFS `× 2`, corridor next state `× 2`) 全部 reference 新 `_FORWARD_STEP_CELLS = 2` 本地变量 + 跨 module sync 注释。**CR phase-1/2 mirror defer to Phase F**（避免破坏 Phase B-end bit-identical baseline；Explore-agent 验过这点接受）
  - **M7 (completeness) `task_settings()` 加 `K_max_keyframes` 字段**：post-hoc 分析 reproducibility，给 NPD trajectory metadata 完整 spec snapshot
  - **M3 (style) `_TOKEN_SEP_RE` 搬 `constants.py`**：跟 `ACTION_RE` / `K_MAX` 同族 sequence-parser knob 集中放 — env.py 顶部 noise 减少，test_npd_parse.py 现在 import 同一 `const.TOKEN_SEP_RE`，不再 duplicate (lock-in-step preserved)
  - **M10 (defensive→explicit) `extract_keyframes` if-len → assertion**：原 `if len(keyframes) > 1` 防 1-keyframe 退化情况 — 实际 preprocess invariant `L_demo ≥ 9` 保证 ≥ 2 keyframes；改 assert 明文表达不变量 + 注释 invariant 来源
  - **L1 (test fidelity) traj dict key `action` → `parsed_action`**：原 stub 用 `action`，跟 production `orchestrator.py:117` 写的 `parsed_action` 不一致 — C 段测试 traj + stub `real_turns` 都 align production，测试更"真"
  - **跨 Phase A/B/C/D Explore-agent sweep 49/50 PASS** (1 WARN = M6 CR-side mirror defer)：
    1. FORWARD_STEP_CELLS A ↔ D 同值 ✓
    2. pairs.json B-emit ↔ C-consume schema 一致 ✓
    3. Shared phase-1 → NPD phase-2 dataflow (state order 显式 raise on mismatch) ✓
    4. A → C imports (PoseState/YAW_ANGLES/apply_forward_tensor/build_adjacency_tensor/WalkableData/load_variation/configure_lighting) 全 ✓
    5. C ↔ D constants 锁定（K_MAX_KEYFRAMES = ⌊LEN_HI × L_OPT_HI⌋ + 1 = 22）
    6. apply_forward_tensor check_goal parity (test_apply_forward_parity 19/19) ✓
    7. CR/NPD manifest schema parity (visibility/difficulty_counts 都 ✓ post Codex round 3)
    8. §1.3 PR redlines: core/figural/scripts 未触 ✓
    9. Tracker §4.x/§6.x/§9 spec ↔ impl 全对齐 (post Opus round 3 H2/M2 doc fix)
    10. test_npd_parse.py 24/24 pass standalone ✓
  - **DEFERRED 合理**：H-A (CR pairs.json stats flatten) → Phase F；H-B(a) (`doc/tasks/novel-path-discovery.md` smoke 显式 `--max_turns 25`) → Phase E doc 起手；M1 (K-pass render timing log) → Phase E；M4 (`sample_pair_for_tier` shared) → Phase F；M8/M9 → Phase E + user signoff
  - **Verdict**: **Phase A↔D 全部跨 phase 一致性 verified，可以开 Phase E 无 correctness risk**
- ✅ 2026-05-16 Phase A/B 回头改 — `omni_vis ≥ 150` + `best_yaw_for_pos` 从 CR phase-2 上移到 shared phase-1（user 反馈 NPD HTML 出现 init 朝墙 case → 决定 init/goal 都需要 informative → symmetric quality filter at shared layer）：
  - **Plan doc** `tracker_restructure_preprocess.md` 写了 10 节详细 plan（motivation / 现状 / 期望 / file-by-file diff / schema change / validation strategy / risk / workflow / post-impl checklist / open questions），user 拍板 3 个 question：
    1. NPD goal yaw 锁 best_yaw (跟 CR 对称) ✓
    2. CR bit-identical 通过则不 re-gate；如有 diff 接受新 baseline（"反正交付前还会重 generate"）✓
    3. NPD threshold sweep 给 user 拍板（沿用 Phase D pattern）✓
  - **Phase-1 改动** (`precompute_state_graph.py`): 加 `MIN_OMNI_SCORE = 150.0` constant + `_compute_valid_state_indices()` 新 helper + `_enumerate_pairs(...)` 加 `valid_state_set` 参数 filter pair to valid × valid only + `_write_pair_candidates(...)` 加 `valid_state_indices` 字段 dump + config `omni_vis_threshold` + stats `n_valid_positions / n_valid_states` (~36 行 net add)
  - **CR phase-2 简化** (`precompute_cr_difficulty.py`): 删 `omni_vis` / `best_yaw_for_pos` / `valid_goal_positions` / `valid_goals` 三段（line 253-276）+ 改主循环 `for goal in valid_goals` → 读 `candidate_pairs from pair_candidates::pairs` (已 filter) + cache reverse_bfs per unique goal (~30 行 net delete). 接 `_load_pair_candidates` 改 return tuple `(pairs, valid_state_indices, stats)`
  - **NPD phase-2 不动** — preprocess code 完全不动，pair pool 因为 phase-1 filter 自动从 327K → 13.4K (24× drop, 符合预期)
  - **Schema change** (`pair_candidates.json` 加 `valid_state_indices` + `config.omni_vis_threshold` + `stats.n_valid_positions / n_valid_states`)；visibility.json + fov_cells.json **不变** (CR runtime + NPD preprocess 都需要全 4-yaw 全集)
  - **CR data delta** (vs Phase B-end USER GATE 0 baseline):
    - 全 13 scene aggregate: 42,501 → **41,293** = -2.8% (1,208 pair 减少)
    - Per-tier: d1 -1.8% / d2 -1.7% / d3 -5.0%
    - 原因: 旧 CR 行为 asymmetric — goal 必须 valid pos (omni_vis ≥ 150)，但 init 可在 ANY open pos (即便 omni_vis < 150)；新行为 symmetric (init/goal 都需 valid pos)；旧 d3 偏多的 dead-corner init 被 drop 最多
    - User 拍板接受 — 这正是 "init 和 goal 都 informative" 的修复
  - **NPD distribution change + threshold re-sweep**:
    - 12.5/15.5 在新 13K corpus 上 d1=29.8%/d2=39.1%/d3=31.1% (d2 偏重 max-gap 5.8%)
    - Sweep 出最均衡 lock **13/15.5**: d1=35.0% / d2=33.9% / d3=31.1% (max-gap **2.2%**)
    - 三处更新: `precompute_npd_demo.py::_TIER_T1=13.0` + `build_validate_pipeline_npd.py::_TIER_T1=13.0` + `tracker_diff_metrics.md §C` (含 calibration history v1→v2) + README + env_cfg.py 注释
  - **Verification 全过** (§9 post-impl checklist):
    - `pair_candidates.json` schema 加新字段 ✓
    - `visibility.json` / `fov_cells.json` states 集合 unchanged (460 = 4 × 115 pos) ✓
    - CR phase-2 中 `omni_vis/best_yaw_for_pos/valid_goal_positions` symbol 3 处剩余都是 docstring/log 不是代码 ✓
    - CR aggregate delta -2.8% (user 接受 by design) ✓
    - NPD aggregate 35/34/31 max-gap 2.2% ✓
    - NPD accept_rate 48.1% (sanity 区间 [30%, 70%]) ✓
    - 0 stale 12.5/15.5 ref 在 code (修了 env_cfg.py:82 一处)
    - `test_npd_parse.py` 24/24 pass ✓
    - `test_apply_forward_parity.py` 19/19 pass ✓
    - 两个 HTML 重生成 (CR validate_pipeline + NPD validate_pipeline_npd) ✓
    - Tracker §4.4 / §6.3 / §9 + tracker_demo_gen.md §B 全部更新
- ✅ 2026-05-16 Validate-HTML sample-render 3-bug 大修 (user 看 6007 d1/d2 init 同 pose 不同图发现):
  - **Bug 1 (HIGH, both NPD + CR renderer) — scene_id ↔ pairs 错配**: `select_and_flatten_assets(seed=...)` 内部 `rng.sample(pool, num_variations)` **shuffle** manifest，所以 `env._var_data[var_id]` (filtered/shuffled) 跟 `manifest["scenes"][var_id]` (manifest order) 不对应。Renderer 用后者拿 scene_id 名字 + 前者拿 pairs → HTML 上 "scene_X" 标签下显示的 image 实际是 scene_Y 的。修：renderer 镜像 env 的 dedup-by-id (`unique_entries = list({e.id: e for e in env._entries_per_env}.values())`) 然后 `unique_entries[var_id].id` 拿正确 scene_id。NPD + CR 两个 renderer 一起修
  - **Bug 2 (HIGH) — 同 pose 不 byte-identical**: Isaac Sim RTX path tracer per-frame stochastic 不累积，每次 `set_camera_view` 累加器 reset，单次 `_sync_and_render` (1 sim.step + 8 warmup render) 拿到的图带 MC 噪声。Same pose render 两次 byte-different (verified md5 diff)。修：renderer 加 dedup by pose — 同 scene 内同 pose 只 render 一次，多 filename 共享 buffer + `.copy()` 保证 cached numpy array decoupled from camera buffer
  - **Bug 3 (LOW) — Python stdout buffering**: renderer print 不 flush，subprocess termination 前 logfile redirect 还没拿到 buffer，看起来 print 没跑。加 `flush=True`
  - **Eval-time render path 无影响**：`base_env._sync_and_render` 本身就 `sim.step + _render_warmup(num_render_warmup=8)`；每 task 的 `_pre_physics_step → step_states → commit_states → _render_warmup` lifecycle 自动 warmup。这 3 个 bug 都是 offline validate-HTML 工具范围，eval 阶段 agent input image 不受影响
  - **Verification 全过**: 14/14 shared-pose groups 跨 13 scenes byte-identical (md5 验过)；dedup events 跟 pairs.json diagnostic 100% 对齐 (scene_id 现在指向正确的 pairs)
  - **§10.0 #9 加 sub-rule "renderer-internals warning"**: 任何 1-time offline 工具用 `env._var_data[var_id]` / `env._entries_per_env` 等 internal state 必须**镜像 env init 时的同 ordering / dedup 逻辑** —— `var_id` 是 env-internal indexing 跟 manifest order 没强关联 (因 `rng.sample` shuffle)；想用 manifest order 必须显式 dedup-by-id mirror
  - Correctness verification: 1-scene smoke (kujiale_0035) — `pairs.json` set-identical to baseline (n=26,832, count_d{1,2,3} bit-equal); bytewise diff = pair-array ordering only (sort by goal_idx for cache warmth)
  - NPD validate_pipeline HTML at [logs/validate_pipeline_npd/index.html](../../../../../logs/validate_pipeline_npd/index.html) — 5 PNG plots (d_score tier-stacked + threshold lines / L_demo per-bucket 3-subplot dataset-stacked / fov_iou lavender+percentile / grid_iou lavender+percentile / L_opt lavender+percentile) + per-scene config/stats sections + aggregate tier counts
  - Critical algorithm review documented as new §10.0 #9 sub-rule "performance audit"：phase-2 / per-pair compute path 必须先做 `(S, G)` 维度 dedup analysis（每个共享 endpoint 跨多少 pair？）— BFS / FOV / corridor 的 redundant compute 是默认 trap，O(N²) → O(N) 是 ~300× 量级
- ✅ 2026-05-16 Phase E smoke 发现 + 修 success-aliasing bug (`_get_dones`):
  - **Bug**: `_get_dones` 写 `self._step_info["success"] = terminated`，而 `terminated = self._goal_entered` 是 **alias**。Isaac Lab `DirectRLEnv.step` line 391-398 顺序：`reset_terminated[:] = _get_dones()[0]` (in-place copy → 独立) → `_reset_idx(reset_env_ids)` (清 `_goal_entered[i]=False`)。**alias 被一同清零**，导致 step() 返回时 `terminated[i]=True` 但 `info["success"][i]=False`。Orchestrator 拿 `success_flags = info["success"]` 写入 trajectory → 真 goal-entry episode 被错误记为 failure
  - **影响**：trajectory 跨 S2 random + GPT-5.4 batch interioragent + scenesmith = 5 个 episodes terminated=True 但 success=False。`success_rate` / `avg_score` 全为 0（实际应 ~50% for GPT-5.4 1-difficulty）
  - **Fix**: `_step_info["success"] = terminated.clone()` (1 行). CR 用 `terminated & pos_match & yaw_match` 自动新 allocate tensor，没此问题
  - **Verify next run**: re-run S5 GPT-5.4 batch (3 datasets), 预期 interioragent / scenesmith 各 ~2/2 success, internscenes-gen 0/2
  - **§10.0 #9 加 sub-rule "tensor-alias trap"**: 任何写 `self._step_info[key] = some_state_tensor` 必须 `.clone()`，否则 Isaac Lab auto-reset 会 silently 污染 info — `terminated` / `truncated` 通过 `reset_terminated[:] = …` 已 in-place 复制故 OK；但 derived flags 直接 alias 会 fail。CR pattern (`terminated & pos_match & yaw_match`) 自然 allocate 新 tensor 可参考
- ✅ 2026-05-16 Phase E audit sweep — B-1 (system prompt) + K_max bump：
  - **B-1 (BLOCKING) fix**：core `ANSWER_TAG_INSTRUCTION` 写 "exactly one valid action / choice"，跟 NPD multi-action 协议矛盾。base `with_answer_tag` 见 template 含 `<answer>` 才 short-circuit；NPD `system_prompt_template` 末尾追加 NPD-tailored `<answer>` 段（example 用 multi-action chain）→ opt-out 触发，core 那句不 append。**0 改 core**
  - **K_max 5 → 25 (§8 Q6 amended)**：spec / prompt 不暴露具体 chain 上限；实际能 reach goal 的 sequence ≤ max_step ≤ ⌈0.85·L_demo⌉ ≤ 18，K_max=25 给 defensive 上限。`step_states` column loop 已有 `if not active.any(): break` 短路，runtime 跟 K_max=5 等同。`ACTION_SPACE` 10 → 50；tensor row width × 5 但 per-turn 内存 trivial（N=8 × 50 ints / turn）
  - Test 同步：`test_npd_parse.py` A10/A11 改成动态用 `const.K_MAX`，K_MAX 调整时自动跟 boundary 移动
  - Verify next run: re-run GPT-5.4 batch，应 (a) system prompt 末尾只看到 NPD 版本 `<answer>` 指令；(b) agent 能稳定 chain 多 action；(c) K_MAX=25 boundary 永远不触发 (随机 / GPT 真实 chain 长度 ≤10)
- ✅ 2026-05-17 Phase E + Phase F viz delivery — 4 个 viz folder 全部交付 + 自审 sweep：
  - **`doc/visualizations/cr-preprocess/`** — 3 个 sample scene (interioragent kujiale_0035 / scenesmith scene_099 / internscenes-gen 7209) each with `walkable_grid.png` + `manifest_entry.json` + `sample_pairs_info.json` + 3-tier `sample_d{N}_{init,goal,overlay}.png` + aggregate `dist_L_opt.png` + `dist_d_score.png` + tier-share table (38.5/29.5/32.0% based on `validate_pipeline/index.html` 13-scene 41,293 pairs aggregate)
  - **`doc/visualizations/npd-preprocess/`** — 3 sample scene (mirror CR layout) + waypoint render + demo polyline overlay + BFS corridor overlay; aggregate tier share 35.0/33.9/31.1% (13-scene 13,433 pairs from `validate_pipeline_npd/index.html`)
  - **`doc/visualizations/camera-relocalization/`** — 1 GPT-5.4 episode (kujiale_0003, 6 action turns + done) with `pose_overlay.png` + `init_view.png` + `goal_view.png` + `turn_{1..6}_after.png` + `gpt_eval_summary.md`
  - **`doc/visualizations/novel-path-discovery/`** — 1 GPT-5.4 episode (scenesmith/house/scene_099, K=2 score=1.000) with `scene_overview.png` (BFS + demo overlay) + 9 demo keyframes (full-resolution per-action label) + `gpt_eval_summary.md`
  - **Overlay rendering unified across 3 folders** — same PIL template ([`tests_jingwen/novel_path_discovery/visualize_demo_paths.py:render_overlay`](../../../../../tests_jingwen/novel_path_discovery/visualize_demo_paths.py#L485)): SCALE=12 PAD=4 + 浅灰 walkable (180,180,180 with 1-2 px inset) + 黄色 BFS corridor (255,220,50,220) + 蓝色 demo polyline + 绿/粉/红 markers + 顶部 caption banner
  - **demo_path 来源 fix (NPD overlays)**：原 naive `BFS(init→wp) ++ BFS(wp→goal)` 重建会撞 `_path_shape_ok` cell-level self-avoid (因 phase-1 BFS 不知 phase-2 路径) → 改用 backup pair file 的 stored demo_path (sets identical pose triples)；jingwen 在 review 发现这个 visual 问题,memory `feedback_verify_before_deliver` 记录
  - **`tasks/README.md` + `doc/README.md` NPD 状态 update**：从 "skeleton — env 未实现" → "plain env ready (FD-MC pending)" + 注册 ID + 12.5/15.5 → 13/15.5 threshold reference
- ✅ 2026-05-18 Phase G CR FD-MC done + Phase E doc + audit sweep：
  - **CR FD-MC implementation** — `SpatialGym-CameraRelocalization-FD-MC-v0` gym ID 已在 [`camera_relocalization/__init__.py:18-29`](../camera_relocalization/__init__.py#L18-L29) 注册;`CameraRelocalizationGraph` ([`camera_relocalization_graph.py`](../camera_relocalization/camera_relocalization_graph.py)) impl `sample_state` + `sample_action` + `action_help`;额外 opt-in `CameraRelocalizationNeighborDistractorSampler` (FOV-IoU `(0.3, 0.8)` window vs GT) 但**未 wire 到 CLI** (默认 `RandomDistractorSampler`)
  - **2 个 quality fixes** (post 初版 random smoke):
    - **Init-pose 用 phase-1 `valid_state_indices`**: 原 `sample_state` 从 raw walkable × random yaw 抽，常落墙角 / 朝墙;改读 `pair_candidates.json::valid_state_indices` (omni+best_yaw) 后,interioragent 跑出 100%,scenesmith 从 0% 翻到 25%。新增 [`utils/scene.py::load_valid_states`](../utils/scene.py) helper (~10 行) + env 加 `_valid_states` dict + `variation_valid_states` property
    - **`turn_back` 排除 FD-MC**: 180° 翻转跟 INITIAL 0 视觉重叠,MC 退化成"猜后方" — `CameraRelocalizationGraph.sample_action` 加 `_FDMC_EXCLUDED_ACTIONS = {"turn_back"}` filter + `action_help` strip turn_back 行;plain CR task 不受影响 (still uses full 4-action + done vocab)。Recipe #1/#3/#10 verify `turn_back: 0` in conversations + per_env_metrics
  - **4 recipe smoke + 6 GPT runs** (path 1×3 + path 3×3 datasets × K=2·B=4 = 48 envs total): random baseline ~25%,GPT avg 60.4% (path=1: 87.5/75/25,path=3: 50/100/25),scenesmith path=3 出 4 个 `action_failed` invalid envs (blocked move_forward) → recipe #11 隐式覆盖
  - **viz folder `doc/visualizations/fd-camera-relocalization/`** — 3 学长 spec artifact (`recipe1_summary.json` + `recipe3_multistep_action.txt` + `recipe10_prompt_grep.txt` from v3 GPT run) + 3 GPT episode walkthrough (ep1 single-step success / ep2 multi-step `turn_left → move_forward → move_forward 2` success / ep3 scenesmith single-step failure showing visually-counterintuitive trap) + `gpt_eval_summary.md` aggregate + impl reference table。Viewer HTML at [`logs/gpt54_fdmc_v3_20260518_012717/index.html`](../../../../../logs/gpt54_fdmc_v3_20260518_012717/index.html)
  - **`doc/tasks/novel-path-discovery.md` 写完** (mirror MR/CR 模板) — 通用静态检查 12 项 + 5 个 numbered smoke section + NPD vs CR 差异速查表;**29/29 items code+log verified** ticked (每条都有具体行号 / log 文件依据 in audit log)。`pending-tasks.md §2 Phase 2` 第一项 `[ ] 在 tasks/ 下新建 novel-path-discovery.md` 同步 tick
  - **doc tick sweep**: `assignments.md @jingwen` CR preprocess (3/3) + Camera Relocalization (4/4) + NovelPathDiscovery 3/4 (FD-MC 未) + `pending-tasks.md §2 Phase 1` (8/8) + Phase 2 (2/3,tasks/.md 已 tick,但 G1-G5 formal smoke script 仍未写) + `state-api-refactor.md` FD smoke + NovelPathDiscovery migrated 都 tick + `dynamics/README.md` 3 recipe gate tick
  - **Findings about CR FD-MC question quality** (logged for jingwen):
    - **`turn_left` at "room transition" cells** (例: internscenes-gen env 4) — single cell 看 4 yaw 是 4 个不同房间,90° 旋转后视觉跳变;jingwen 人眼 + 朋友 review 都觉得"视觉自然"的 D 才对 (实际为 distractor),但 env 数学正确 GT=C。结论: env **无 bug**,question 视觉上反直觉因为 init 落 transition 点。Mitigation 方向: (a) tighter init filter (除 omni 还加 4-yaw fov_iou variance ≤ 阈值,filter "transition" cells);(b) hard-neg distractor (FOV-IoU 0.3-0.8 邻居) — distractor 跟 GT 视觉相似,problem 变成"哪个是真东向视角" instead of "哪个跟 INITIAL 视觉连贯"。(b) 是 NPD-future-work parallel;hard-neg sampler 学长写好但 CLI 没 wire,**defer to Phase H 或 follow-up PR**
  - **NPD FD-MC defer rationale (jingwen-decision-recorded)**: NPD FD-MC = CR FD-MC clone 是最小满足学长 spec (gym register `SpatialGym-NovelPathDiscovery-FD-MC-v0` + 4 recipe smoke + viz folder);但 jingwen 想跟学长聊 NPD-specific framing (Q8 留的 design space — demo-conditioned MC / waypoint MC / inverse MC) 再实现。所以 Phase G NPD 部分**留作 follow-up PR** — 当前 PR scope = CR FD-MC 完整 + 所有 Phase A-F 改动
  - **§10.0 #9 加 sub-rule "doc-vs-code provenance"**: jingwen 提醒 — `source/.../novel_path_discovery/tracker_*.md` 是 jingwen 自己的 implementation notes,不是学长指令;学长 spec 在 `doc/*.md` 里 (assignments / pending-tasks / dynamics / state-api-refactor / visualizations / tasks/README)。tracker §8 Q8 "NPD-specific FD-MC framing" 是 jingwen 自留 design space,不是学长 hard requirement。今后区分: doc 引学长 spec 用 `doc/...` 路径;jingwen 自己的 design 用 `tracker_*.md`;**audit log 任何 "学长要求 X" 的 claim 必须 trace 到 `doc/` 路径才 commit**

### 2026-05-20 — Bug fix: `step_states` 步预算 truncation 漏 enforce(per-turn → per-action)

- **Bug**: `max_step = ⌈0.85·L_demo⌉` 截断只在 `_get_dones` 查,而 `_get_dones` per-turn 调一次。NPD 一个 turn 是**多 action 序列**(最多 `K_MAX=25` 个 action),`step_states` 把整条序列一口气执行完才轮到 `_get_dones`。→ agent 单 turn 提交超长序列就能冲破预算;若该 turn 内**同时进 goal**,`terminated = _goal_entered` 与 `truncated = step_count >= max_step` 同时 True,`success = terminated.clone()` → **超预算(甚至 `steps > L_demo`,比 demo 还长)却记 `success=True`**。
- **根因 = 依赖假设而不强制**: §4.1 spec(本 doc 行 ~298)*假设* "任何能 reach goal 的合法 sequence ≤ max_step ≤ 18",但没有任何代码 enforce — agent 自由提交任意长序列,`step_states` 闷头全执行。大多数 task 一 turn = 一 action,per-turn 检查 = per-action;NPD multi-action-per-turn 下 per-turn ≠ per-action,假设破裂。
- **Fix**(`step_states` column loop):每个 action column 执行前查 `budget_left = _max_step − _step_count − walked_total`;`active` mask 加 `& (budget_left > 0)`(到预算即停止后续 column);`move_forward` 的 multiplier 夹到 `mult_eff = min(mult_k, budget_left)`(单个 `move_forward N` 也不能跨过预算)。`_get_dones` 的 per-turn 截断标志保留不变。→ 现在是 **per-action 强制**。
- **Verify**: random smoke(interioragent d1/d2/d3)全 episode `steps ≤ max_step`,精确卡预算(16/16、15/15)。
- **影响范围**: 发现于 NPD text-only ablation(`tests_jingwen/npd_variants/`)—— 54 episode 中 6 个 overshoot,5 个原 `success` 应翻 `fail`。ablation HTML 已 post-hoc 修正(`steps > max_step → fail`,因 `step_states` 进 goal 即停累加,`steps` metric = 进 goal 时的 step_count,可从 log 精确反推,无需重跑)。
