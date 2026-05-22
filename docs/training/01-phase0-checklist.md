# Phase 0 MVP Checklist

> **目标**：跑通 verl + Mental Rotation GRPO，得到第一条 training curve。
> **范围**：MVP 单进程、单任务。Phase 1+ → [00-roadmap.md](00-roadmap.md)。

## 📍 状态 (2026-05-21)

- **代码**：7 模块 + 22 unit tests 已在 `rl_train` 分支
- **设计**：D 阶段细节落地见 [04-verl-runner-design.md](04-verl-runner-design.md)（v0.7.1 实证 + code skeleton + ADR 修正）
- **本机**：未装、未跑 — §TODO 11 条 → 第一条 100-step curve
- **铁律**：失败回到上条 TODO 找根因；不绕过、不 try/except、不改 `BaseVLMEnv` / `spatial_gym_core`

---

## 🎯 TODO — 顺序执行

| 阶段 | TODOs | 目标 | 需 GPU |
|---|---|---|---|
| **A** | A1–A5 | 装环境 + 本地自检 | — |
| **B** | B1    | verl 自身跑通（隔离我们代码影响） | ✓ |
| **C** | C1    | 真 env 上验 GRPO 不变式 | ✓ |
| **D** | D1–D3 | AgentLoop 子类 + dry run | ✓ |
| **E** | E1–E2 | 第一条 100-step curve | ✓ |

### A. 本地自检（无 GPU）

- [x] **A1 — 装 train extension**

  前提：`spatial_gym_core` 已装好（`setup_isaac.sh extras` 会做这件事）。
  train 是 `spatial_gym.*` namespace 下的兄弟扩展，runtime 复用 core 里
  的 [`spatial_gym.protocol`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) —— 没有 core，`reward.py` / `rollout_collector.py` 第一行
  import 就会炸。

  ```bash
  pip install -e SpatialGym_RLTraining/source/spatial_gym_train
  ```
  **Check**：
  - `python -c "import spatial_gym.train; print(sorted(spatial_gym.train.__all__))"`
    → `['Rollout', 'RolloutCollector', 'SpatialGymVecEnv', 'TrainRewardCfg', 'compute_trajectory_reward', 'make_vlm_env']`
  - `python -c "from spatial_gym.protocol import TurnRecord, IMAGE_PLACEHOLDER, NOOP, init_conversation, make_turn_record; print('ok')"` → `ok`

- [x] **A2 — 跑 22 个 unit test**
  ```bash
  cd SpatialGym_RLTraining && pytest tests/ -v
  ```
  **Expect**：`22 passed in <1s`，全程无 AppLauncher / 无 Isaac Sim
  **Fail**：按测试名查 §附录 B（含每条不变式 + "最严重的红"标注）

- [x] **A3 — 验 train 与 Isaac Lab 解耦**
  ```bash
  python -c "
  import sys, spatial_gym.train
  heavy = [m for m in sys.modules if m.startswith(('isaaclab','omni','pxr'))]
  assert not heavy, f'train pulled heavy modules: {heavy}'
  print('ok, no isaaclab in import chain')
  "
  ```
  **Fail**：train 某文件偷拉 `spatial_gym.core` heavy module，违反 [02-directory-structure.md](02-directory-structure.md) §4 依赖图

- [x] **A4 — 验 configs YAML 合法**
  ```bash
  python -c "
  import yaml
  yaml.safe_load(open('SpatialGym_RLTraining/configs/_base/grpo_base.yaml'))
  yaml.safe_load(open('SpatialGym_RLTraining/configs/grpo_mental_rotation.yaml'))
  print('ok')
  "
  ```
  顺手翻一遍 `grpo_mental_rotation.yaml`，确认 `env.num_variations × env.num_repeats` 跟 actor batch 期望对齐（K×B 是 GRPO 分组的硬约定）。

  > 语法合法但 Hydra compose / CLI override / env_cfg 物化出问题 → §附录 C

- [x] **A5 — 装 verl (pinned) + vLLM**
  ```bash
  pip install "verl @ git+https://github.com/volcengine/verl@bec9ef74768dd201881cd4e54cd0385e87caae27"
  pip install vllm
  ```
  pin = v0.7.1（2026-03-16 release）。理由：[03-references.md](03-references.md) §Phase 0 pin
  **Check**：`python -c "import verl, vllm; print(verl.__version__, vllm.__version__)"` 不报错

### B. 验 verl 自身能跑

- [ ] **B1 — verl 自带 multi-turn `agent_loop` demo**
  ```bash
  cd $(python -c "import verl, os; print(os.path.dirname(verl.__file__))")
  # ls examples/agent_loop/ → 挑最小一份 demo 跑
  ```
  **目的**：把 verl + vLLM 链路自身跑通；这一步崩了与我们代码无关，先排 verl 装的问题。

### C. 真 env 上验 GRPO 不变式

- [ ] **C1 — 同 variation 同初态**
  写一次性脚本（AppLauncher 必须先跑）：
  ```python
  from spatial_gym.train import make_vlm_env
  env = make_vlm_env("SpatialGym-MentalRotation-v0", num_variations=2, num_repeats=4)
  obs, _ = env.reset()
  assert obs["text"][0] == obs["text"][1] == obs["text"][2] == obs["text"][3]
  assert obs["text"][4] != obs["text"][0]
  print("ok: K×B GRPO invariant holds on real Mental Rotation")
  ```
  A2 在 fake env 上守过同一不变式（[test_same_variation_same_initial_state](../../SpatialGym_RLTraining/tests/test_gym_adapter.py)），但 fake ≠ 真。
  **Fail**：改 Mental Rotation env 实现，**不改 train 层**

### D. AgentLoopManager 子类 + dry run

> **细节设计在 [04-verl-runner-design.md](04-verl-runner-design.md)**。这里只列 sprint TODOs；任何"为什么"都到那边查。

- [ ] **D1 — 读 verl 找模板**
  浏览 `verl/experimental/agent_loop/single_turn_agent_loop.py` 作为最简 `server_manager.generate` 用法参考；`AgentLoopManager` 父类入口在 `agent_loop.py:880-1070`。完整代码引用见 [04-verl-runner-design.md](04-verl-runner-design.md) §附录 A。

- [ ] **D2 — 实现 `SpatialGymAgentLoopManager`**
  按 [04-verl-runner-design.md](04-verl-runner-design.md) §8 code skeleton 改 [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py)：
  - `AgentLoopManager` subclass + FQN 注入（**不用** `AgentLoopBase` — Isaac singleton 下 per-row 并发失效，design §1.1）
  - `async def generate_sequences(batch) -> DataProto`：每 turn `asyncio.gather` K_active 个 vLLM 调用 + 单次 batched `vec_env.step()`
  - **不自算 advantage** — `non_tensor_batch["uid"]` 透传 input batch，verl 在 `compute_grpo_outcome_advantage` 按 uid groupby 算 `(r-μ)/σ`
  - **不抄 `_postprocess`** — driver 端 stub-instantiate `AgentLoopWorker` 复用（design §8.3）
  - `vec_env` 注入走 class-level `_INJECT` dict（design §8.2 — trainer 调点只 4 个固定 kw）

  Sub-checklist（每步独立可验，见 [04-verl-runner-design.md](04-verl-runner-design.md) §10）：
  D2.0 prep → D2.1 stub dataset → D2.2 manager skeleton import → D2.3 tokenization helpers → D2.4 DataProto packing → D2.5 5-step dry run → D2.6 100-step curve（≡ E1）

- [ ] **D3 — 5-step dry run**
  ```bash
  python SpatialGym_RLTraining/scripts/train_grpo.py \
      --task SpatialGym-MentalRotation-v0 \
      --train_config grpo_mental_rotation \
      --headless \
      trainer.max_steps=5
  ```
  **Expect**：5 个 gradient step 完成 + reward shape 正确 + advantage range 不爆炸
  **Fail**：用 systematic-debugging skill 排根因，**不要 try/except 绕过**

### E. 第一条 curve

- [ ] **E1 — 100 step 训练**
  reward 有上升趋势即过关（不要求收敛 / 不要求 SOTA）。

- [ ] **E2 — 收尾**
  - 截图 → `docs/training/results/2026-05-mental-rotation-first-run.png`
  - 更新本 doc §状态："未跑" → "第一条 curve at <date>"
  - Phase 0 收官 → [00-roadmap.md](00-roadmap.md) Phase 1

---

## 🚫 反模式

| 类别 | 不要做 |
|---|---|
| 框架范围 | 同时支持 verl + OpenRLHF + TRL；写 HTTP/gRPC server；写 generic "training framework abstraction" |
| 规模冒进 | 一上来上 72B 模型；一上来多任务 / 多进程 |
| 接口稳定性 | 改 `BaseVLMEnv` 接口 |
| 依赖方向 | 让 train 依赖 `MultiTurnOrchestrator` **class**（共享 helper 走 `spatial_gym.protocol`，**不复制**） |
| 重复定义 | 在 train 重复定义 `protocol/core` 已有的 dataclass（如 `TurnRecord`）— 直接 import 复用 |
| 验证侥幸 | 把 commit 历史的 "22/22 tests 通过" 当成 "你机器上通过" — A2 就是为这条存在 |

---

## 附录 A — 代码盘点（reference，非 TODO）

7 个已提交模块 + 跟原 plan 的偏离。

| 模块 | 作用 | 跟原 plan 的偏离 |
|---|---|---|
| [`protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) | namespace-root 纯 Python 契约层。常量 `IMAGE_PLACEHOLDER` / `NOOP`；类型 `MessageContent` / `Message` / `Conversation` / `VLMAgent` / `TurnRecord`；工厂 `build_user_content` / `init_conversation` / `append_user` / `append_assistant` / `make_turn_record`。`core/` 下原符号点全部 re-export | 原 plan `core/conversation_builder.py` → namespace 根目录。否则 `from spatial_gym.core.X` 会先跑 `core/__init__.py`（Isaac Lab heavy），train 拖不开 |
| [`train/gym_adapter.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/gym_adapter.py) | `SpatialGymVecEnv` 把 `BaseVLMEnv` 包成 batched + monotone `active_mask`（auto null-action filler）+ 暴露 `system_prompt` / `null_action` / `num_repeats` / `variation_id`；`make_vlm_env(task_id, **overrides)` helper | — |
| [`train/reward.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/reward.py) | `TrainRewardCfg`（4 weights：`w_env` / `w_success` / `w_step` / `w_format`）+ `compute_trajectory_reward(turns, cfg)` pure function；`w_env=0` ↔ sparse 同代码路径 | 原 plan 3 个独立函数 → 合并 1 dataclass + 1 函数 |
| [`train/rollout_collector.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/rollout_collector.py) | `Rollout` dataclass + `RolloutCollector.collect(vlm, max_turns)`，emit text-level rollouts；`turns` 经 `protocol.make_turn_record()` 构造 | 原 plan 含 tokenization（`prompt_ids` / `response_ids` / log_probs / mask）→ 留给 verl_runner，避免与 verl 内置一份 drift |
| [`train/verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | **ADR**：`AgentLoopManager` subclass via FQN 注入（**不是** `AgentLoopBase` —— async-per-rollout 不合 Isaac singleton）。当前 stub；设计见 [04-verl-runner-design.md](04-verl-runner-design.md)；实现待 D2 | — |
| `configs/_base/grpo_base.yaml` + `configs/grpo_mental_rotation.yaml` | Qwen3-VL-2B-Instruct，vLLM tp=1，`rollout.n=1`（复制由 K×B env 完成），GRPO 分组由 `verl_runner` 显式做，不靠 verl prompt-hash 自动分组 | — |
| [`scripts/train_grpo.py`](../../SpatialGym_RLTraining/scripts/train_grpo.py) | 入口：AppLauncher 先跑 → import figural / environmental（让 gym.register 生效）→ import `verl_runner.main` | — |

---

## 附录 B — 测试盘点（A2 失败时查表）

### B.1 `tests/test_gym_adapter.py` — 7 tests

> **最严重的红**：`test_same_variation_same_initial_state`（断 GRPO 分组）/ `test_inactive_envs_receive_null_action`（断 latch → reward / format penalty 双计）

| 测试 | 守什么不变式 |
|---|---|
| `test_reset_returns_batched_obs` | reset 返回 K×B = 2×4 = 8-env batched obs；`active_mask` 全 True；info 含 `valid` |
| `test_step_returns_per_env_rewards` | step 返回 per-env `(obs, rewards, terminated, truncated)` 张量 shape 正确 |
| `test_active_mask_updates_on_done` | 发 `done` 的 env 进入 inactive，其它保持 active |
| `test_inactive_envs_receive_null_action` | inactive env 即使外面发非 noop，wrapper 也补 `null_action`（counter 不前进 — 防 double-count） |
| `test_system_prompt_exposed` | `env.system_prompt` 透传到 `BaseVLMEnv.get_system_prompt()` |
| `test_same_variation_same_initial_state` | **GRPO 关键**：同 variation 的 B 个 env reset 后 obs 文本相同（C1 在真 env 上再验一次） |
| `test_correct_done_yields_reward` | env-side reward 正确归到每个 slot：var 0 (goal=1) 全 1.0，var 1 (goal=2) 全 0.0 |

### B.2 `tests/test_reward.py` — 8 tests

> **最严重的红**：`test_mask_env_atom_via_w_env_zero`（reward 一旦分支化，未来加变体就要碰 train 层）

| 测试 | 守什么语义 |
|---|---|
| `test_default_cfg_zero_weights_yields_env_atom_only` | default `w_env=1` 其它 0 ⇒ total = ∑ env atoms |
| `test_success_bonus_added_once_at_terminal` | `w_success=1` 只在 terminal turn 加 +1 一次 |
| `test_step_penalty_per_real_turn` | step penalty 按 `parsed_action != noop` 计数 |
| `test_format_penalty_per_unparseable_turn` | parse 失败每条 -0.1 |
| `test_mask_env_atom_via_w_env_zero` | **关键**：`w_env=0` 与 sparse 同代码路径（加变体 = 改权重，不开分支） |
| `test_weighted_combination` | 4 项加权和与手算一致 |
| `test_empty_trajectory_returns_zero` | 空 turns ⇒ 0（不要 NaN） |
| `test_success_bonus_not_applied_on_truncation` | truncation ≠ success — max-turn cutoff 不发 bonus |

### B.3 `tests/test_rollout_collector.py` — 7 tests

> **最严重的红**：`test_variation_ids_grouped_by_num_repeats`（分组键算错 → D2 verl_runner emit 的 `(r-μ)/σ` 会按错的组归一化 → **整个 GRPO 训练目标都是错的**）

| 测试 | 守什么语义 |
|---|---|
| `test_collect_returns_one_rollout_per_env` | K×B 个 env ⇒ K×B 条 `Rollout`（条数不漏不重） |
| `test_variation_ids_grouped_by_num_repeats` | **GRPO 分组键唯一源**：`variation_id = env_idx // num_repeats` |
| `test_success_propagates_to_rollout` | env-side reward 透传：var 0 全成功，var 1 全失败 |
| `test_done_envs_dont_extend_conversation` | done 的 env conversation 长度冻结（防 inactive filler 进对话） |
| `test_turns_match_turnrecord_schema` | 每条 turn 含 `protocol.TurnRecord` 全部 7 字段（与 orchestrator schema 同源） |
| `test_conversation_grows_with_turns` | 对话长度公式：`system + first user + (assistant + next user) × max_turns` |
| `test_reward_uses_train_reward_cfg` | reward 用 `TrainRewardCfg` 算，不是 hardcode |

---

## 附录 C — Config 调试（A4 之后碰到 config 问题）

按依赖顺序排：上条不过下条不用看，fail 在哪条哪条就是根因。
脚本都在 [`scripts/debug/`](../../SpatialGym_RLTraining/scripts/debug/)（conda env `spatial_gym_rl` 已激活的前提下直接 `python <脚本>`）。
**§C.1–C.3 + §C.5–C.6 不需要 AppLauncher**，一并跑：

```bash
bash SpatialGym_RLTraining/scripts/debug/run_all_no_isaac.sh
```

### C.1 `CONFIG_DIR` 锚点对不对

```bash
python SpatialGym_RLTraining/scripts/debug/c1_config_dir.py
```

**Expect**：打印 `.../SpatialGym_RLTraining/configs` + `ok`
**Fail**：你工作目录的祖先里有另一个同时含 `configs/` 和 `source/` 的目录 → 把 `_find_configs_dir` 的 anchor 条件挪严（如再要求含 `pyproject.toml`）

### C.2 yaml compose 通不通

```bash
python SpatialGym_RLTraining/scripts/debug/c2_compose.py
```

**Expect**：打印 env / train / actor / rollout / trainer 五段完整 yaml + `actor.model` 非空 + `ok`
**Fail**：
- `MissingMandatoryValue` → 哪个 key 没填
- `ConfigKeyError` → `defaults:` 链里 preset 名拼错 / 文件不存在
- `AssertionError: actor.model is empty` → 新 task config 忘了填 `actor.model`

### C.3 CLI override 是否生效

```bash
python SpatialGym_RLTraining/scripts/debug/c3_cli_override.py
```

**Expect**：`env.num_repeats = 8` + `actor.optim.lr = 2e-06` + `ok`
**Fail**：override 没进 compose（检查 `hydra_decorator` 里 `overrides = [a for a in sys.argv[1:] if "=" in a]` 是否被 argparse 吃掉）。
**注**：本检查只覆盖 decorator 自身。若 C.3 过但 [`scripts/train_grpo.py`](../../SpatialGym_RLTraining/scripts/train_grpo.py) 实跑 override 不生效 → 怀疑入口脚本里 `parse_known_args` + `sys.argv` 重写那段把 hydra 参数吃了。

### C.4 `env_cfg` dataclass 物化（需 AppLauncher）

```bash
python SpatialGym_RLTraining/scripts/debug/c4_env_cfg.py
```

**Expect**：三个数值与 yaml `env:` 块一致 + `num_envs == num_variations × num_repeats` + `ok`
**Fail**：
- 前者不一致 → CLI override 没穿到 dataclass（`resolve_env_cfg` 里 `OmegaConf.to_container` / `env_cfg.from_dict` 出错）
- 后者不一致 → `BaseSpatialEnvCfg.__post_init__` 没算对 K×B
- `AttributeError: ... has no attribute 'foo'` → 你写了 `env.foo=bar` 但 `foo` 不在 EnvCfg dataclass schema（旧版 `+env.` 拒绝逻辑现在的"自然"报错点）

### C.5 K×B GRPO 不变式预警（不需 AppLauncher）

```bash
python SpatialGym_RLTraining/scripts/debug/c5_kxb_invariant.py
```

**Expect**：`ok`
**Fail**：`verl_runner.main` 里有同样的 assert，提前在 config 层抓比启完 Isaac Sim 再炸省时间。改 yaml 让两边对齐即可。

### C.6 `TrainRewardCfg` schema 漂移（不需 AppLauncher）

```bash
python SpatialGym_RLTraining/scripts/debug/c6_reward_schema.py
```

**Expect**：`ok`
**Fail**：`TypeError: __init__() got an unexpected keyword argument ...` 或 `missing required argument` → yaml `train.reward` 块的字段名跟 [`TrainRewardCfg`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/reward.py) dataclass 不对齐。改 yaml 或同步 dataclass。
