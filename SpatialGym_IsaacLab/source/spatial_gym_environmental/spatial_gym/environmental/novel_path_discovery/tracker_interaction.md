# Novel Path Discovery — Interaction & Action Scheme（已 close, v2）

> 这部分跨多次 senior meeting + Round 4 brainstorm 已**全部 close**，本文件保存所有细节。
> 状态总览见 `tracker.md`；其它议题（demo 算法 / difficulty / metrics）见 `tracker_demo_gen.md` / `tracker_diff_metrics.md`。
>
> **v2 change log**（post 2026-05-13 senior meeting）：
> - **删除 `look` action**；active 阶段每 turn 都返回 observation（与 camera_reloc 等其他 task 一致）
> - **Action set 减回 4 个**：`move_forward [N]` / `turn_left` / `turn_right` / `turn_back`
> - 旧"盲走 + 主动探查"paradigm 取消，改为标准"multi-action 导航 + 每 turn 渲染"
> - Metrics 端从 `look_count` 改为 `turn_count`（见 `tracker_diff_metrics.md`）

---

## 1. 任务范式：Demo 观察 + 多动作主动导航

| 阶段 | Agent 看到 |
|---|---|
| **Demo (passive, turn 0 一次性给)** | K 张第一人称 keyframe 图 + 每帧标 action 文本（`Frame N (after move_forward 3): [image]`）。连续 `move_forward` 合并 **最多 3 步一帧**（详见 §4c）。`description.md` 提的 ≤ 15 帧是参考上限；按 demo length [1.5L, 1.75L] + cap=3 实际 K 一般在 ~6–12 之间 |
| **Active (turn ≥ 1)** | 每 turn 输入 **action sequence**（一个或多个 action 逗号分隔）；env 顺序执行 sequence 后渲染**最终 pose** 的 first-person view 一张图返回 + 文字 feedback（本 turn 执行了什么、累计步数、demo 长度）|

> Demo 只在 turn 0 给一次（与 camera_reloc 一致）；后续 conversation history 自然保留。
> 每 turn 用的 turn 数会进 metrics（鼓励 multi-action chain；详见 `tracker_diff_metrics.md`）。

---

## 2. Action Schema（4 个 action，与 camera_reloc 完全一致）

- `move_forward [N]` — N ≥ 1。**整个 action 是 all-or-nothing**：N 步中任何一步撞墙 → 整个 `move_forward N` revert（沿用 `apply_forward_tensor` 既有语义）
- `turn_left` / `turn_right` / `turn_back` — 1 step each

**没有 `done`**（spec 故意设计）：
- 关闭 image→pose 重定位通道（防 T6 能力泄漏）
- agent 进入 Goal cell → oracle 自动 success
- prompt 里直接说"到了会自动 success"，**不提 "done"**

---

## 3. Action Sequence 语义（每 turn 多动作）

每 turn agent 输入**一段 action sequence**（可以是 1 个动作，也可以是多个逗号分隔）：

```
e.g. "move_forward 3"
e.g. "move_forward 3, turn_left, move_forward 2"
e.g. "turn_left, turn_left"  # 等价于 turn_back
```

**Sequence 执行规则**：

- 按顺序执行每个 action
- **遇到 blocked 动作 → 截断 sequence**：blocked 之前已执行的 action 保留；blocked 那个动作**整体 revert**（per camera_reloc，例：`move_forward 5` 在第 3 cell 撞墙 → 整个 5 步全部 revert，pos 不变）；blocked 之后的 action 丢弃
- **进入 Goal cell（任何 sub-step 中）→ 立即终止**：例 `move_forward 5` 在第 3 cell 进 Goal → walked 3 cells、停在 Goal、`terminated=True`、success；该 action 自己 partial-execute（**与 blocked 情况非对称**）；后续 sequence action 丢弃。需要扩展 `apply_forward_tensor` 加 per-cell Goal-check
- **Goal 判定只比 position（ix, iy），忽略 yaw**：`description.md` 原文"进入 G 所在 cell" → cell-level only
- 没遇到 blocked / Goal 进入 → 整个 sequence 全部执行
- **每 turn 末尾，env 渲染 agent 最终 pose 的一张 image** 返回（无 image-injection-by-look 这种复杂事）

**举例**：

| Input | Executed | 末尾 image |
|---|---|---|
| `move_forward 3, turn_left, move_forward 2` | mf3 ✅, tl ✅, mf2 ✅ | 1 张（最终 pose）|
| `move_forward 3, turn_left, move_forward 5`（mf5 撞墙）| mf3 ✅, tl ✅；mf5 ❌(整段 revert+blocked) | 1 张（mf3 完 + tl 完的 pose）|
| `move_forward 5`（第 3 cell 进 Goal）| walked 3 cells, ✅ success(`terminated=True`) | 终止，不返回（episode 结束）|

---

## 3a. Action Sequence 详细 Parsing 规则

**输入格式**：

- 一行字符串，actions 用**逗号 + 可选空格**分隔。`,`、`,` 、`,`   都行
- 单 action 可单独输入（无逗号）：`"move_forward 3"`、`"turn_left"` 都合法
- **大小写不敏感**（沿用 `re.IGNORECASE`，与 camera_reloc 一致）
- 周围 whitespace tolerated；多余的 comma / space 宽松 trim

**Multiplier**：

- `move_forward N` 中 N 是 unsigned integer ≥ 1
- 不写 N → default 1
- `move_forward -3` 不允许（unsigned；与 camera_reloc 同）

**有效 action 集合**：`move_forward [N]` / `turn_left` / `turn_right` / `turn_back` —— **4 种**

**Parse 失败处理**（all-or-nothing per turn，**复用 BaseMultiTurnVLMEnv 的 fail_prompt 机制**）：

- 整个输入字符串无法 parse 为合法 action sequence → **整 turn 算 NOOP**，agent 收 fail_prompt
- 即使部分能 parse、部分不行（如 `"move_forward 3, foobar, turn_left"` 中 foobar 是错的）→ **整个 turn 都丢弃**，agent 收 fail_prompt
- 不做"部分 parse 部分执行"，避免歧义

**合法输入示例**：

```
move_forward 3
move_forward 3, turn_left, move_forward 2
turn_left, turn_left              # 等价于 turn_back（实际 yaw 转 180°）
move_forward 1, move_forward 1    # 等价于 move_forward 2（不实用但合法）
```

**非法输入示例**（→ fail_prompt + NOOP turn）：

```
move_back 3                        # 无 move_back action
move_forward -3                    # 负数不允许
look                               # v2 已删 look action
go north                           # 任意 free text
```

---

## 4. Per-turn Feedback 内容

每 turn 返回 **1 张 image + 1 段文字**。

**给（文字）**：

- ✅ **本 turn 成功执行的 action list**（仅这一 turn，不是 episode 累计）
- ✅ Failed action（如果有 blocked，标 "blocked by wall"——但**不**展开"后续 X, Y 被 dropped"，因为 initial prompt 已说规则）
- ✅ **累计成功执行的 step 数**（move 每 cell +1 + turn +1；与 BFS path 长度计算一致）
- ✅ **Demo length**（与 step count 同一计算方法，方便 agent 对照）

**给（image）**：

- ✅ **每 turn 1 张**——agent 最终 pose 的 first-person view（sequence 执行完后渲染）
- 用 `<IMAGE>` placeholder 注入，跟 camera_reloc 模式一致

**不给**：

- ❌ Pose / cell coords（防 image→pose 通道）
- ❌ "你离 Goal 还有多远" 之类的距离 hint
- ❌ Remaining budget（不暴露 `⌈demo_len × 0.85⌉` 数字）
- ❌ Dropped action 的具体清单（rules 已在 initial prompt 里说）
- ❌ Turn count（agent 自己数就行；只在 metrics 端 count）

---

## 4a. Feedback 模板（每 turn 一条 user message 给 agent）

**通用骨架**：

```
This turn executed: {executed_actions}{failed_clause_if_any}.
Steps so far: {step_count} / demo length {demo_len}.

CURRENT view: <IMAGE>
```

`{failed_clause_if_any}`：仅当本 turn 有 blocked 时拼接 `". Failed: {action} (blocked by wall)"`。

### Case 1: 全成功，无 block

```
This turn executed: move_forward 3, turn_left, move_forward 2.
Steps so far: 6 / demo length 22.

CURRENT view: <IMAGE>
```

### Case 2: 撞墙

```
This turn executed: move_forward 3, turn_left. Failed: move_forward 5 (blocked by wall).
Steps so far: 4 / demo length 22.

CURRENT view: <IMAGE>
```

### Case 3: 单 action turn

```
This turn executed: move_forward 1.
Steps so far: 7 / demo length 22.

CURRENT view: <IMAGE>
```

### Case 4: Parse 失败（NOOP turn，复用 BaseMultiTurnVLMEnv fail_prompt 机制）

复用 base 的 fail_prompt 模板（与 camera_reloc 一致），可能内容大致：

```
Could not parse your input. Valid actions:
  move_forward [N], turn_left, turn_right, turn_back
Combine with commas, e.g. "move_forward 3, turn_left".
Your turn was wasted (no action executed). Try again.

CURRENT view: <IMAGE>
```

> **简化之处**：
>
> - **不显示 dropped action 详情**（rules 已在 initial prompt 说过）
> - "executed" 仅指本 turn（不累计）；"steps" 是累计
> - 每 turn 一定有 1 张 image（即使 NOOP，view 没变，仍 render 当前 pose）

---

## 4b. Initial Prompt 模板（turn 0 唯一一次）

参照 camera_reloc 风格（Objective / Image input / Actions / Note / Strategy / Examples / Reply）。**简洁第一**。

### System prompt（task spec）

```
You are a navigation agent in an indoor scene.

Objective: Reach the Goal cell from the Start by a path SHORTER than the demo you'll see. Episode auto-terminates with SUCCESS when you enter the Goal cell — there is no `done` action.

Image input:
  Turn 0 — DEMO: keyframe images of a SUBOPTIMAL tour from Start to Goal, each captioned with the action that produced it.
  Turn 1+ — CURRENT: your first-person view after each action sequence you submit.

Actions (chain multiple per turn, comma-separated; {step}m grid, 90° rotations):
  move_forward [N] — move N×{step}m forward (default 1; counts as N steps)
  turn_left        — rotate 90° counterclockwise (1 step)
  turn_right       — rotate 90° clockwise (1 step)
  turn_back        — rotate 180° (1 step)

Note: If `move_forward N` is blocked at any sub-step, the whole action reverts and any actions after it are dropped. If the reply fails to parse, the entire sequence is discarded (no steps charged).

Strategy:
  1. The demo is a SURVEY of the layout, not a route to copy — a shorter path between Start and Goal already exists; find it.
  2. Each turn, reply with one action or chain several — fewer turns = higher score, so plan ahead.

Examples:
  move_forward 3
  move_forward 3, turn_left, move_forward 2
  turn_back, move_forward 4

Reply with one or more comma-separated actions.
```

### User message at turn 0（demo presentation）

```
DEMO (suboptimal, length {demo_length} steps):

Frame 1 (Start state):
  [image]
Frame 2 (after move_forward {N}):
  [image]
Frame 3 (after turn_left):
  [image]
...
Frame K (Goal state):
  [image]

You are now at the Start state (your current view = Frame 1). Find a shorter path to the Goal cell.
```

> Turn 0 **没有单独的 CURRENT image**：Frame 1 就是 agent 起点 view，无需重复渲染。Turn 1+ 会有单张 CURRENT view image。

### User message at turn ≥ 1

仅 §4a feedback 模板内容。无额外结尾问句。

---

## 4c. Demo Keyframe 选择规则（决定 turn 0 给 agent 多少帧 + 哪些帧）

**不变**——这是 demo presentation 规则，跟 active phase 的 look 删除无关。

**输入**：demo 算法（`tracker_demo_gen.md`）输出的 state path = `[s_0, s_1, ..., s_{L_demo}]`。

**目标**：把这个 state path 转成 K 个 keyframe 输出，每帧附 action label。

### 合并规则（cap = 3）

- **连续 `move_forward` 单步**合并成一个 chunk，**chunk 最大 3 步**。超过 3 步的连续 forward 拆成多个 chunk（3 + 3 + ... + 余数）。理由：避免长直走廊只给 1 帧（agent 失去中段空间感）。
- **任何 turn**（left / right / back）= 独立 1 帧，不合并。
- **第一帧** = Start state，label = `Start state`，无 preceding action。
- **最后一帧** label 拼接 `(Goal state)`。

### 算法（pseudocode）

```python
def extract_keyframes(state_path, cap=3):
    """state_path → list[(state, label)]"""
    if not state_path:
        return []
    keyframes = [(state_path[0], "Start state")]
    for i in range(1, len(state_path)):
        prev, cur = state_path[i-1], state_path[i]
        if cur.yaw == prev.yaw:                 # forward (pos changes by 2 cells, yaw unchanged)
            last_state, last_lbl = keyframes[-1]
            if last_lbl.startswith("after move_forward"):
                cnt = int(last_lbl.split()[-1])
                if cnt < cap and last_state.yaw == cur.yaw:
                    keyframes[-1] = (cur, f"after move_forward {cnt+1}")
                    continue
            keyframes.append((cur, "after move_forward 1"))
        else:                                   # turn (pos same, yaw differs)
            yaw_diff = (cur.yaw - prev.yaw) % 4
            tname = {1: "turn_left", 3: "turn_right", 2: "turn_back"}[yaw_diff]
            keyframes.append((cur, f"after {tname}"))
    # mark final frame as Goal
    if len(keyframes) > 1:
        last_state, last_lbl = keyframes[-1]
        keyframes[-1] = (last_state, f"{last_lbl} (Goal state)")
    return keyframes
```

### 例子

| state path 动作序列 | 合并后 keyframe label 序列 | K |
|---|---|---|
| `mf, mf, mf, mf, tl, mf, mf, mf, mf, mf` | Start, mf 3, mf 1, tl, mf 3, mf 2 (Goal state) | 6 |
| `mf, mf, tl, mf, mf, tr, mf, mf, mf` | Start, mf 2, tl, mf 2, tr, mf 3 (Goal state) | 6 |
| `mf×8`（直走 8 步无 turn） | Start, mf 3, mf 3, mf 2 (Goal state) | 4 |

### 关键约束 / 不变式

- 每个 keyframe 的 image 在 **该 keyframe 末尾的 (pos, yaw)** 渲染（即执行完 label 标的 action 之后）。Start state 例外——直接是 S 的 view。
- 标签里的 `move_forward N` 中 `N ≤ cap = 3`。
- description.md 提的"≤ 15 帧"是绝对上限——L_demo ∈ [1.5·L_opt, 1.75·L_opt] + L_opt ∈ [6, 12] + cap=3 → 实际 K 几乎不会超过 ~12（实测 mean=9.9, range [8, 16], 见 `tracker_demo_gen.md` v2 viz 节）。
- **cap = 3 lock**（post 2026-05-14，跟 demo gen `MAX_CONSECUTIVE_FORWARDS = 3` 对齐）：demo 生成已强制 path 内没有连续 ≥4 步 forward，所以 keyframe 合并 cap 设 3 是**严格匹配**的。若以后改算法约束（如允许连续 4 步），cap 同步调整。

---

## 5. Step / Turn Counting

| 动作 | 计 step? | 计 turn? |
|---|---|---|
| `move_forward N` | **每个 cell 计 1 → +N**（与 BFS path 长度一致） | — |
| `turn_left/right/back` | +1 | — |
| 1 个 turn 的整个 sequence（无论包含多少 sub-action）| 该 sequence 内 action 各自计 step | **+1 turn** |

`step_count`：per-env、累计、用于 truncation。
`turn_count`：per-env、累计、用于 metrics scoring（详见 `tracker_diff_metrics.md`）。

**Truncation 双层**：
- **env 层**：`step_count >= max_step`（= ⌈0.85·demo_len⌉, per L_demo）→ `truncated=True`。override `_get_dones`，**不**用 DirectRLEnv 默认的 `episode_length_buf`（一个 turn 含多个 sub-step，episode_length_buf 语义不一致）。
- **orchestrator 层**：`OrchestratorCfg.max_turns = 25`（固定）—— orchestrator (`spatial_gym_core/orchestrator.py:86`) `for turn in range(max_turns)` 全局 cap，防 parse-fail 死循环。NPD 没 `done` action 所以必须有 turn cap 兜底。

env 端 `turn_count` 仍按 per-env 维护（每次 `step_states` 被调 +1，含 NOOP / parse-fail）写入 `_step_info["extras"]["turn_count"]` 供 metrics 用。

详见 `tracker_implementation_notes.md` §4.1。

**实现层面 reminder**：state-API refactor 后 (PR #12)，task envs 不再写 `_pre_physics_step`，而是 override `step_states(actions) → dict | None`。`step_count` 等 per-turn 副作用通过返回 dict 流入 `_step_info["extras"]`（base 自动 merge）。详见 `tracker_implementation_notes.md`。

---

## 6. `done` 完全不加

- agent 没有任何 done 类动作
- 进入 Goal cell → oracle 自动 success
- prompt 里直接说"When you enter the Goal cell, the episode auto-terminates with SUCCESS"，**不提 "done"**
