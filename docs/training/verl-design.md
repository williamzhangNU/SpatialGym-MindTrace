# verl Runner 设计（Phase 0 D 阶段）

> 目标：把 [verl_runner.py](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) 的占位实现落地为 `SpatialGymAgentLoopManager`。
> Pin：**verl v0.7.1** ([commit `bec9ef74`](https://github.com/volcengine/verl/tree/bec9ef74768dd201881cd4e54cd0385e87caae27))，本地装在 conda env `spatial_gym_rl` 的 `verl/` site-package。
> 状态：design v6（2026-05-22），第三轮对核 0.7.1 真实源码后修正：(1) config 结构必须套用 verl `actor_rollout_ref.*`，(2) `tensor_model_parallel_size` 字段名，(3) stub packer 补 `reward_loop_worker_handles=None`，(4) 加 Conversation → HF chat 转换 helper。代码已按 `verl/` 子包组织（见 [§3](#3-部件位置图)），`verl_runner.py` 只剩 60 行 `main()`。
> **当前进度**：D2.0–D2.5 code 完成（A3 / 30 unit tests / P3 / P5 全过）。**D2.5 dry run（5-step）+ D2.6（100-step curve）deferred** — 需 GPU + Qwen3-VL-2B 权重，见 [§11](#11-d2-实施-checklist)。B/C 阶段（验 verl demo + 真 env K×B 不变式）未做 → 见 [§10 pre-flight](#10-开工前-pre-flight)。

---

## 总览

### 我们在做什么

让 verl 的 GRPO 训练循环用我们的 Isaac Sim K×B 环境。每个训练 step，verl 拿
**K×B 条完整的 multi-turn trajectory**，按 variation 分组算 advantage，更新 actor 一次。

接口是 verl 的 **`AgentLoopManager`** 抽象 — 我们 subclass 它，往里塞一个 K×B 同步推进的 multi-turn rollout loop。

### 架构（一张图）

```
┌───────────────── driver process (Ray PPO trainer) ─────────────────┐
│                                                                    │
│  [verl] RayPPOTrainer.fit()                                        │
│   │                                                                │
│   │  for each training step:                                       │
│   │   ├─ [verl] batch = K 行占位 × repeat(B) = K×B 行（B 共 uid）  │
│   │   │                                                            │
│   │   ├─ ┌────────────────────────────────────────────────────┐    │
│   │   │  │  [ours] SpatialGymAgentLoopManager                 │    │
│   │   │  │  ─────────────────────────────────────────────      │    │
│   │   │  │   await generate_sequences(batch):                 │    │
│   │   │  │     for turn in max_turns:                          │    │
│   │   │  │        gather(vLLM.generate)  # K_active 并发       │    │
│   │   │  │        vec_env.step(actions)  # 一次 batched step   │    │
│   │   │  │        append assistant + next user msg             │    │
│   │   │  │     pack K×B AgentLoopOutput → DataProto            │    │
│   │   │  │   ← 返回整个 batch 的所有完整 trajectory             │    │
│   │   │  └────────────────────────────────────────────────────┘    │
│   │   │           │                        │                       │
│   │   │           ▼                        ▼                       │
│   │   │  [ours] SpatialGymVecEnv    [verl] AsyncLLMServerManager   │
│   │   │     (Isaac Sim 单例)               │                       │
│   │   │                                    ▼                       │
│   │   │                            [verl] vLLM replicas (Ray)      │
│   │   │                                                            │
│   │   ├─ [verl] compute_advantages   # 按 uid groupby (r-μ)/σ      │
│   │   └─ [verl] actor.update         # 一次 GRPO update            │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘

图例：[ours] = 我们要写的    [verl] = verl 已经提供的，我们直接用
```

### 几个范围要先讲清

- **`generate_sequences` 一次返回整个 batch 的所有 trajectory**（每条完整 multi-turn），不是每 turn 调一次
- multi-turn loop 完全在 `generate_sequences` 内部展开，对外只露 "batch in, batch out"
- 每个 training step：`generate_sequences` 调一次 → trainer 算 advantage 一次 → `actor.update` 一次
- manager 只管 "rollout 产出"；vLLM 起 / weight-sync / GRPO advantage 全是 verl 干的

### 工作清单

| 状态 | 文件 | 内容 |
|---|---|---|
| **新建** | `scripts/verl/build_stub_dataset.py` | 生成 K 行占位 parquet（verl trainer 硬要 `data.train_files`） |
| **新建** | `data/stub_K{K}.parquet` | 上面脚本的产物（gitignore） |
| **新建** | `source/.../train/verl/{__init__,manager,tokenization}.py` | verl 集成子包；`manager.py` 装 `SpatialGymAgentLoopManager` |
| **修改** | [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | 占位 → 薄入口 `main()`（< 60 行） |
| **修改** | `configs/grpo_mental_rotation.yaml` | `defaults: [ppo_trainer, _base/grpo_base@_global_, _self_]` + `hydra.searchpath` → 继承 verl ppo_trainer.yaml（[§8](#8-config-改动)） |
| **修改** | `configs/_base/grpo_base.yaml` | shrink 到只剩 `env:` / `train:`（verl 部分由 base 继承） |
| **不动** | `gym_adapter.py` / `reward.py` / `rollout_collector.py` / `hydra_decorator.py` / `vlm_env.py` / `mental_rotation_env.py` 等 | verl-free 边界由 [A3 测试](README.md#a--本地自检无-gpu已完成) 守 |

### 关键决策

继承 verl 的 `AgentLoopManager`（**不是** `AgentLoopBase`） — 后者每 rollout 一个 coroutine，跟 Isaac Sim 单进程单例不兼容。详见 [§1](#1-选型为什么不是-agentloopbase)。

---

## 1. 选型：为什么不是 `AgentLoopBase`

verl 提供两个 multi-turn 扩展点：

- **`AgentLoopBase`** — 每个 rollout 一个 async coroutine（[agent_loop.py:521-528](#R2)），verl 内置 `asyncio.gather` over K×B rollouts。适合每个 env 独立的场景（tool use、纯文本 multi-turn）。
- **`AgentLoopManager`** — 整个 batch 的入口，我们自己管 K×B 怎么并发（[agent_loop.py:1029-1054](#R2)）。适合 env 间有共享 state、需要 batched step 的场景。

Isaac Sim 是**单进程单例** — K×B 个并行环境共享同一个 simulator，必须**一起 step**。这立刻决定了选型：

| | `AgentLoopBase` | **`AgentLoopManager` subclass** ✅ |
|---|---|---|
| Isaac singleton 适配 | K×B 个 coroutine 必须 barrier rendezvous 到一次 `env.step()` → per-row 并发卖点失效 | 单次 batched `vec_env.step()`，天然 lockstep |
| 进程位置 | worker 是 Ray actor，要把 Isaac 装进去得 fork worker init 加 GPU placement | manager 在 driver 实例化（[ray_trainer.py:838-843](#R6)）— Isaac 已经在的位置，零迁移 |
| 复用 verl 的 DataProto packing | 自动 | 借用 verl 一个 worker 的方法（[§9.3](#93-dataproto-packing--借用-verl-不抄)）— 同样不抄代码 |

→ AgentLoopBase 的 per-row 并发卖点在我们场景下变成负资产。改 AgentLoopManager subclass，"复用 verl 能力" 一条不丢（[§2](#2-verl-用了什么我们写了什么)）。

> Ray actor 自己包 (vec_env + vLLM) 的第三方案不评估：会丢掉 verl 的 `RolloutReplica` weight-sync / sleep 机制。

---

## 2. verl 用了什么、我们写了什么

按 "**直接 import** > **借用 verl 方法（不抄代码）** > **自己实现**" 顺序，最大化复用。

### 2.1 [verl] 直接用

| 符号 | 我们怎么用 | 出处 |
|---|---|---|
| `AgentLoopManager` | subclass 它 | [agent_loop.py:902](#R2) |
| `AgentLoopOutput` (Pydantic) | 当 per-rollout 中间表示。⚠️ **不在** package `__all__`，必须 `from verl.experimental.agent_loop.agent_loop import AgentLoopOutput` | [agent_loop.py:177](#R2) |
| `AgentLoopWorker._postprocess` + `_agent_loop_postprocess` + 2 个 helper | 在 driver 里 new 一个 worker（绕过它的 `__init__`），手动设 4 个 attr，借它的方法把 `list[AgentLoopOutput]` 转成 `DataProto`。详见 [§9.3](#93-dataproto-packing--借用-verl-不抄) | [agent_loop.py:569 (async) / 693 / 728 / 789](#R2) |
| `AsyncLLMServerManager` | 父类 `super().create()` 起完 vLLM + LB 后，我们 new 一个给 driver 端 manager 用（同 [agent_loop.py:419-422](#R2) 模式） | [agent_loop.py:135-166](#R2) |
| `apply_chat_template` | 直接 import；**别自己写** chat template 拼接 | [`verl/utils/chat_template.py`](#R3) |
| `omega_conf_to_dataclass` | 把 parent 已设好的 `self.model_config` (raw DictConfig) 转 `HFModelConfig` dataclass，拿 `.tokenizer / .processor`（**不是** 从 `worker_group` 拿） | [`verl/utils/config.py:23`](#R3a) |
| `compute_grpo_outcome_advantage` | verl 按 `non_tensor_batch["uid"]` 自动 groupby 算 `(r-μ)/σ`，我们什么都不做 | [core_algos.py:268-331](#R7) |
| `auto_await` decorator | 装饰 async 方法兼容 sync 调用点 | [`verl/utils/ray_utils.py:97`](#R4) |

### 2.2 [ours] 自己写（≤ 120 LoC）

- multi-turn lockstep loop（[§4](#4-多-turn-执行流程)）
- per-rollout token 簿记（一个 dataclass）
- `_conv_to_hf` — Conversation → HF chat format（[§9.4](#94-conversation--hf-chat-messages-转换不能省)）
- `_tokenize_convo` / `_tokenize_last_user`（薄薄包一层 `apply_chat_template`）
- `_INJECT` 注入模式（[§9.2](#92-vec_env-注入)）
- K 行占位 parquet 生成脚本（[§7](#7-dataset-占位)）

---

## 3. 部件位置图

| 层 | Repo / 路径 | 关键文件 | 角色 |
|---|---|---|---|
| Isaac Sim env | `SpatialGym_IsaacLab/source/spatial_gym_core/` | `base_env.py` / `vlm_env.py` / [`protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) | 张量 step + 图像渲染 + system prompt |
| Phase 0 目标 task | `SpatialGym_IsaacLab/source/spatial_gym_figural/` | [`mental_rotation/`](../../SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym/figural/mental_rotation/) | Mental Rotation env |
| Vec env adapter | `SpatialGym_RLTraining/.../train/` | [`gym_adapter.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/gym_adapter.py) | `SpatialGymVecEnv` 把 `BaseVLMEnv` 包成 batched + monotone `active_mask` |
| Reward 组合 | 同上 | [`reward.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/reward.py) | `TrainRewardCfg` + `compute_trajectory_reward` |
| 非-verl rollout 路径 | 同上 | [`rollout_collector.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/rollout_collector.py) | eval / benchmark；manager 不调，仅 loop 结构可参考 |
| **verl 集成入口（本文档目标）** | 同上 | [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | 只装 `main(task_id, cfg)` — 60 行薄入口 |
| **verl 集成实现** | 同上 | [`verl/manager.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/manager.py) + [`verl/tokenization.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/tokenization.py) | `SpatialGymAgentLoopManager` + `_RolloutTokens` + chat / token helpers |
| 入口脚本 | `SpatialGym_RLTraining/scripts/verl/` | [`train_grpo.py`](../../SpatialGym_RLTraining/scripts/verl/train_grpo.py) + [`build_stub_dataset.py`](../../SpatialGym_RLTraining/scripts/verl/build_stub_dataset.py) | AppLauncher → task register → `verl_runner.main`；stub parquet 生成 |
| 训练配置 | `SpatialGym_RLTraining/configs/` | `_base/grpo_base.yaml` + `grpo_mental_rotation.yaml` | env / actor / rollout / trainer 全套 |
| verl（外部包） | `…/site-packages/verl/` | `experimental/agent_loop/agent_loop.py` + `trainer/ppo/{ray_trainer,core_algos}.py` | 父类 + trainer fit() 循环 + GRPO advantage |

---

## 4. 多 turn 执行流程

`generate_sequences(prompts)` 每个 training step 被 trainer 调一次，内部做：

1. `vec_env.reset()` 一次 → K×B 个 conversation 初始化（system + 第一条 user msg with goal + current image）
2. **For each turn**（直到 `max_turns` 或所有 env 终止）：
   1. 取 `active = {i | vec_env.active_mask[i]}`；若空则 break
   2. 对每个 active rollout，调 `apply_chat_template` 拿当前 prompt 的 token ids + image list
   3. **`asyncio.gather`** K_active 个 `server_manager.generate(...)` — 用 sticky `request_id` 走 verl `GlobalRequestLoadBalancer`，命中 prefix cache
   4. 每个 active 槽 decode 出 text action；inactive 槽填 `vec_env.null_action`
   5. **一次** `vec_env.step(text_actions)` — Isaac singleton 满足
   6. 对仍 active 的 rollout：append assistant msg + append next user msg（含新一张 image），同步往 per-rollout 簿记写 `(asst_ids, asst_logprobs, next_user_ids, new_images)`
3. 每个 rollout 簿记 → `AgentLoopOutput`（包含 reward = `compute_trajectory_reward(...)`）
4. `list[AgentLoopOutput]` → 借用 verl `_postprocess` → 返回 `DataProto`（[§9.3](#93-dataproto-packing--借用-verl-不抄)）

**不变式**：

| # | 内容 | 由谁守 |
|---|---|---|
| I1 | 每 turn **恰一次** `vec_env.step()`（K×B 同步推进）| §4 step 2.5 |
| I2 | inactive env 不发 vLLM 请求、不追加 turn record、wrapper 用 `null_action` 填充 | `SpatialGymVecEnv` + active list 双守 |
| I3 | `response_mask[k] = 1` ⇔ token k 是 assistant 生成（参与 PPO loss）；`= 0` ⇔ 注入的 user obs 或 pad | per-rollout 簿记的 `record_*` 方法 |
| I4 | turn 0 prompt 含 2 张图（goal + current），turn ≥1 user 增量含 1 张 | 簿记分两个接口记 |
| I5 | rollout `request_id` 跨 turn 不变 → prefix cache | manager 启动时建一次 |

---

## 5. DataProto 输出契约

由 verl `AgentLoopWorker._postprocess` 自动产出（[agent_loop.py:789-877](#R2)）。我们只确保喂给它的 `list[AgentLoopOutput]` 内容对。

### 5.1 `batch`（TensorDict, shape `[N=K×B, ...]`）

| Key | Shape | 说明 |
|---|---|---|
| `prompts` | [N, P] | 第一 turn prompt 的 token ids，左 pad 到 `rollout.prompt_length` |
| `responses` | [N, R] | 全 turn (assistant + next_user) 串联，右 pad 到 `rollout.response_length` |
| `response_mask` | [N, R] | 1 = assistant token；0 = user obs 注入 / pad |
| `input_ids` | [N, P+R] | `prompts ⧺ responses` |
| `attention_mask` | [N, P+R] | 1 = 非 pad |
| `position_ids` | [N, 4, P+R] | mrope（Qwen-VL）；verl 用 `processor.get_rope_index` 算 |

### 5.2 `non_tensor_batch`（`np.object_`, shape `[N]`）

| Key | 说明 |
|---|---|
| `uid` | **透传 input batch**（B 行连续共享，详见 [§6](#6-grpo-分组uid--variation_id-但等价)） |
| `multi_modal_inputs` | per row 一个 dict（含 `pixel_values` / `image_grid_thw` 等）|
| `__num_turns__` | per rollout 的 turn 数 |

---

## 6. GRPO 分组：uid ≠ variation_id 但等价

**先澄清一个常见误解**：我们 **不** explicitly 把 `variation_id` 写进 `uid`。我们靠的是 **位置对齐** — verl 和我们 env 都把 "B 个属于同 variation 的 rollout 排成连续 B 行"，结果同 variation 的 B 行**天然共享同一个 uid**，效果跟 `uid = variation_id` 一样。

具体流程：

1. **我们 env**（`SpatialGymVecEnv`）：`env_idx i` 的 `variation_id = i // B`
2. **verl trainer 在我们之前**（[ray_trainer.py:1303-1313](#R6)）：
   - 给 K 行占位 dataset 每行打一个随机 uuid
   - `gen_batch.repeat(rollout.n=B, interleave=True)` → N=K×B 行，每 **B 个连续行共享同一个 uuid**
3. **进 `generate_sequences` 时**：input batch 的 uid 排布跟我们 env 的 variation_id 完全对齐
4. **我们透传** input batch 的 uid 不覆写
5. **verl 在我们之后**（[core_algos.py:268-331](#R7)）：按 uid groupby 算 `(r-μ)/σ`

**前提**：env 的 `i // B` 排布与 verl `interleave=True` 排布完全一致 — 已由 [§4 不变式 I2](#4-多-turn-执行流程) + [§7.3 K×B 硬约定](#73-k--b--rolloutn-硬约定启动时-assert) 守。

→ manager 不算 advantage；只需配 `algorithm.adv_estimator: grpo`（[§8](#8-config-改动)）。

---

## 7. Dataset 占位

`RayPPOTrainer.fit()` 硬要 `data.train_files` parquet。我们的 env 自生 prompt，所以这份 parquet 只是**占位 + 控制每 step 行数（K）**。

### 7.1 Schema（K 行）

| 列 | 必需 | 值 |
|---|---|---|
| `data_source` | ✅（[rl_dataset.py:365](#R8) 无条件读）| `"spatial_gym_stub"` |
| `prompt` | ⚠️ 占位 | `"<env-generated>"` |
| `extra_info` | optional | `{"variation_id": k}` |

### 7.2 生成脚本

新建 `scripts/verl/build_stub_dataset.py`：argparse 收 `--K --out`，pandas DataFrame → parquet。< 60 LoC，无 verl / Isaac 依赖。

### 7.3 K × B × `rollout.n` 硬约定（启动时 assert）

```
data.train_batch_size == env.num_variations == K
rollout.n             == env.num_repeats    == B
→ env.num_envs        == K×B                # 与 verl batch 完全对齐
```

#### ⚠️ 为什么 `rollout.n = B`（不是 1）— 常见误解澄清

直觉容易这么想：env 已经把每个 prompt 并行 B 次了（K×B 个 sim 同时跑），那 `rollout.n` 设成 1 不就行了？**错。** 跑挂的根因有两条：

1. **Batch 形状对不上**。verl trainer 在 [ray_trainer.py:1311-1313](#R6) 做：
   ```python
   gen_batch = batch.repeat(repeat_times=rollout.n, interleave=True)   # K → K * rollout.n 行
   generate_sequences(gen_batch)                                        # 收到 K * rollout.n 行
   ```
   我们 `env.num_envs = K×B`。`generate_sequences` 必须返回 `len(gen_batch) == num_envs` 行的 `DataProto`。若 `rollout.n = 1` → `gen_batch` 只有 K 行 → manager 不知道往 vLLM 发几个并发请求 / 收几条 trajectory → DataProto packing 时 N 对不上 → 直接 trainer error。

2. **GRPO 组退化为 size=1**。verl 给每行 stub parquet 打**随机 uuid**（[ray_trainer.py:1303-1305](#R6)），`interleave=True` repeat 后**每 `rollout.n` 个连续 row 共享同一个 uuid → 同一个 GRPO group**。若 `rollout.n = 1` → 每个 group 只有 1 个 sample → `(r-μ)/σ` 退化（σ=0，被 ε=1e-6 救但 advantage 直接被 noise 主导）→ 训练目标失效。

> **正确做法**：`rollout.n = ${env.num_repeats} = B`。env 侧复制 + verl 侧 repeat **同时做** — 不是冗余，而是 **位置对齐** 的两端：env 的 `variation_id = env_idx // B` 排布跟 verl `interleave=True` 排布完全一致，所以同 variation 的 B 个 rollout 天然落进同一个 uid group。详见 [§6 GRPO 分组](#6-grpo-分组uid--variation_id-但等价)。
>
> 启动时由 [`verl_runner.main`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) 的 `assert env_cfg.num_repeats == cfg.actor_rollout_ref.rollout.n` 守住。

---

## 8. Config 改动

### 8.0 必须套用 verl `ppo_trainer.yaml` 作为 base

[`RayPPOTrainer`](#R6) 在 30+ 处硬编码 `self.config.actor_rollout_ref.{actor,rollout,model,ref}` 路径（如 [ray_trainer.py:824](#R6) 的 FQN 读取就是 `actor_rollout_ref.rollout.agent.agent_loop_manager_class`）。我们当前的 flat 顶层 `actor:` / `rollout:` 会让 trainer **完全读不到**，FQN 注入失效 → fallback 到默认 `AgentLoopManager` → multi-turn rollout 彻底走错路径。

→ 项目 yaml 必须改为继承 verl 自带的 `ppo_trainer.yaml`（[`verl/trainer/config/ppo_trainer.yaml`](#R9)），SpatialGym 顶层只保留 `env:` / `train:` 两段（这两段不进 verl trainer）。

#### 8.0.1 入口装饰器搜索路径扩展（保留 `@hydra_train_config` 风格）

`hydra_decorator.py` 现有 `initialize_config_dir(config_dir=CONFIG_DIR)` 只能挂一个目录。为让 Hydra 找到 verl 的 `ppo_trainer.yaml`，我们额外把 verl 的 config 目录拼到 search path —— 通过 yaml 顶层 `hydra.searchpath` 指令即可，不动 decorator 代码。

> ⚠️ **`hydra.searchpath` 必须写在 per-task entry config**，不能下沉到 `_base/grpo_base.yaml` —— Hydra 只在 primary config 里读 searchpath；nested include 的 `hydra:` block 会被忽略（实测：放 `_base/` 里 compose 时报 `Could not load '/ppo_trainer'`）。
> ⚠️ 不要写 `defaults: [override hydra/searchpath@_global_: [...]]` —— Hydra 期望 override 的右侧是 **config 名**（字符串），不是 inline list；会抛 `AssertionError` in `default_element.get_name`。

### 8.1 `configs/_base/grpo_base.yaml`（cross-task 集中：90% 的字段在这里）

```yaml
defaults:
  - /ppo_trainer    # absolute / because this file lives in _base/
  - _self_

env:
  num_variations: 4   # K
  num_repeats:    4   # B

train:
  reward: { w_env: 1.0, w_success: 1.0, w_step: 1.0, w_format: 1.0 }
  max_turns: 200    # safety ceiling; actual cap = env.max_episode_steps (asserted in verl_runner.main)

data:
  train_files: data/stub_K${env.num_variations}.parquet
  val_files:   data/stub_K${env.num_variations}.parquet
  train_batch_size: ${env.num_variations}
  max_prompt_length: 4096
  max_response_length: 512
  image_key: images       # placeholder; env injects images per turn

algorithm:
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: true
  use_kl_in_reward: false

actor_rollout_ref:
  actor:
    optim: { lr: 1.0e-6 }
    use_kl_loss: true
    kl_loss_coef: 0.001
    kl_loss_type: low_var_kl
    ppo_mini_batch_size: ${env.num_variations}
  rollout:
    name: vllm
    tensor_model_parallel_size: 1   # NOT tensor_parallel_size
    response_length: 256
    prompt_length: 4096
    temperature: 1.0
    n: ${env.num_repeats}           # MUST == env.num_repeats; see §7.3 for why not 1
    agent:
      agent_loop_manager_class: spatial_gym.train.verl_runner.SpatialGymAgentLoopManager
      num_workers: 1

trainer:
  project_name: spatial_gym
  n_gpus_per_node: 1
  nnodes: 1
  total_epochs: 1000000   # must outscale total_training_steps; see §8.3
  val_before_train: false
  test_freq: -1
  save_freq: -1
```

### 8.2 `configs/grpo_mental_rotation.yaml`（per-task：只写差异）

```yaml
defaults:
  - _base/grpo_base@_global_
  - _self_

hydra:
  searchpath:
    - pkg://verl.trainer.config       # must be in this entry config; see §8.0.1

task_id: SpatialGym-MentalRotation-v0

# No train.max_turns override — base ceiling (200) is fine; actual cap is
# MentalRotationEnvCfg.max_episode_steps = 20.

actor_rollout_ref:
  model:
    path: Qwen/Qwen3-VL-2B-Instruct

trainer:
  experiment_name: mental_rotation_phase0
  total_training_steps: 100
```

### 8.3 注意事项

- **`task_id` 在顶层**，不在 `env:` 下 — 它是 "选哪个 gym env 来 instantiate" 的 cfg-level 概念，不是 EnvCfg dataclass 字段。`scripts/verl/train_grpo.py` 用 `cfg.task_id` 喂给 `verl_runner.main`。CLI 可正常 override：`task_id=SpatialGym-Other-v0`。
- `actor_rollout_ref.rollout.agent.agent_loop_manager_class` 路径精确 — [ray_trainer.py:824](#R6) 写死。
- `tensor_model_parallel_size` 是 [`RolloutConfig` dataclass 字段名](#R1)。
- `rollout.mode` 在 0.7.1 是 dead config — [ray_trainer.py:821](#R6) 硬编 `async_rollout_mode = True`。继承的 base 默认就是 `async`，**不要**显式写。
- `data.image_key` 字段为占位（verl `RLHFDataset` 读 multi-modal 用），env 自生图所以从未真用到 — 写一个非空字符串避免 schema validation 抱怨即可。
- `trainer.total_epochs` 必须 ≥ `total_training_steps` — verl `fit()` 双退出条件 OR 取先到者（[ray_trainer.py:1286](#R6) 外层 epoch loop，[:1616](#R6) `is_last_step` return）；stub parquet 只 1 batch/epoch，若 `total_epochs=1` 会在 1 step 后自然 return。`verl_runner.main` 启动时 assert 守。

---

## 9. 实现要点（5 个非显然的约束）

不贴 code skeleton — 写 code 时按 [§2 复用清单](#2-verl-用了什么我们写了什么) + [§4 不变式](#4-多-turn-执行流程) 即可。下面只标 5 个写错了会跑挂的点。

### 9.1 Manager lifecycle + main() 入口流

`main()` 的形状（保留 `@hydra_train_config` 风格，[§8.0.1](#801-入口装饰器搜索路径扩展保留-hydra_train_config-风格)）：

```python
# verl_runner.py: main(task_id, cfg) signature unchanged
def main(task_id: str, cfg: DictConfig) -> None:
    env_cfg = resolve_env_cfg(task_id, cfg.env)
    vlm_env = make_vlm_env(task_id, env_cfg=env_cfg)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**OmegaConf.to_container(cfg.train.reward, resolve=True))

    # CRITICAL: write _INJECT BEFORE run_ppo — verl will instantiate the manager
    # inside Ray actors, so this dict is the only channel for vec_env / reward_cfg.
    SpatialGymAgentLoopManager._INJECT = {
        "vec_env": vec_env,
        "train_reward_cfg": reward_cfg,
        "max_turns": cfg.train.max_turns,
        "wandb_logger": wandb_logger,   # WandbRolloutLogger callable; see §12
    }
    # cfg already has actor_rollout_ref / data / algorithm / ... after inheriting ppo_trainer.yaml.
    # SpatialGym-only keys (env / train) ride along — verl's validate_config only reads
    # specific actor_rollout_ref / data / algorithm / trainer paths and ignores the rest,
    # so no masked_copy / key stripping needed.
    run_ppo(cfg)   # verl.trainer.main_ppo.run_ppo — ray.init + validate + RayPPOTrainer
```

> `run_ppo` 调点见 [main_ppo.py](#R10)；它内部 `ray.init` → `validate_config(cfg, ...)` → 实例化 `RayPPOTrainer`，所以 `_INJECT` 必须在 `run_ppo` **之前**写好（Ray actor 启动后再写就晚了）。

Manager `create` 流程 — trainer 在 [ray_trainer.py:838](#R6) 调 `cls.create(config, worker_group, rollout_resource_pool, reward_loop_worker_handles)` — **只这 4 个 kw**。Parent `create()` ([agent_loop.py:946-950](#R2)) 依次 `await` 三个 instance method：

```python
instance = cls(...)                              # __init__ 走 MRO → 我们的 __init__
await instance._initialize_llm_servers()         # 起 vLLM replicas（不动）
await instance._init_global_load_balancer()      # LB 单例（不动）
await instance._init_agent_loop_workers()        # ← instance.* 调用 → MRO 走我们的 override
```

→ **不 override `create()`**。只 override `_init_agent_loop_workers`：
- 设 `self.agent_loop_workers = []`（parent.generate_sequences 会读它做 chunk — 我们也 override 了 generate_sequences，但留个空 list 防御）
- new `self.server_manager = AsyncLLMServerManager(self.config, list(zip(self.server_addresses, self.server_handles)), load_balancer_handle=self.global_load_balancer)` 给 driver 端用（parent **不设** `self.server_manager`，只有 worker 自己设）

为什么 skip Ray worker actor：Isaac Sim 是 process-singleton，多 actor 抢同一 env 必死锁。我们让 driver 进程直接 own vec_env + `AsyncLLMServerManager`。

`__init__` 签名必须**严格匹配** parent 的 4 个 kw（[agent_loop.py:915](#R2)），不能带 `**kwargs`。**parent `__init__` 已经调过 `_get_rollout_and_model_config(config)`**（line 923），把 `self.rollout_config` / `self.model_config` 设为 raw DictConfig。**两者都要转 dataclass**：

- `self.model_config = omega_conf_to_dataclass(self.model_config, HFModelConfig)` — `.tokenizer` / `.processor` 才可访问（worker 在 [line 432](#R2) 是这么做的）。第二参可省 — yaml 里 `_target_` 已经指向 `HFModelConfig`。
- `self.rollout_config = omega_conf_to_dataclass(self.rollout_config)` — `generate_sequences` 用 `cfg.top_p` / `cfg.top_k` / `cfg.calculate_log_probs` 等字段访问 sampling params，必须是 dataclass。漏转 → `AttributeError`。

另外 `__init__` 末尾 cache 一个 `self._packer = self._build_packer()` — packer 是 stateless 的（5 个 attr 都是 `self.*` 指针），按 training step new 一次纯浪费。详见 [§9.3](#93-dataproto-packing--借用-verl-不抄)。

> tokenizer/processor **不在** `worker_group`（它是 `RayWorkerGroup`，没这俩属性）。

### 9.2 vec_env 注入

trainer 调点固定 4 kw，**没有口子**塞 `vec_env`。解：`main()` 在 `run_ppo(cfg)` 之前往 class 写一份共享 dict（`SpatialGymAgentLoopManager._INJECT = {"vec_env": ..., "train_reward_cfg": ..., "max_turns": ...}`，见 [§9.1](#91-manager-lifecycle--main-入口流) 代码）；`__init__` 从这个 dict 读。

弱点：process-global 共享 — Phase 0 单 task 不冲突；Phase 3 多 task 改 per-task Ray actor scope（标 `TODO(Phase 3)`）。monkey-patch / fork trainer 都更糟。

### 9.3 DataProto packing — 借用 verl，不抄

verl `AgentLoopWorker._postprocess` 和 helper 实际依赖 **5 个 attr**：`tokenizer` / `processor` / `rollout_config` / `model_config` / `reward_loop_worker_handles`，**跟 Ray actor / trace / dataset_cls 全无关**。

最后一个 attr 是关键 — `_postprocess` 在 [agent_loop.py:833](#R2) 用 `self.reward_loop_worker_handles is None` 判断 uid 是否透传；`_agent_loop_postprocess` 在 L666 调 `_compute_score`，后者在 L761 又读这个 attr。必须设为 **None**：
- 如果不设：`_compute_score` 抛 `AttributeError`
- 如果设为非 None：uid 透传被 short-circuit（L833 if 不走）

**流程**（注意 async 边界）：

1. 我们构造 `AgentLoopOutput`（per rollout）— `multi_modal_data` 必须是 dict（含 `"images": [PIL.Image, ...]`），不要 None（[agent_loop.py:699](#R2) 的 `output.multi_modal_data.get("images")` 在 None 上会炸）
2. **`await` `packer._agent_loop_postprocess(output, raw_prompt=None)`** → `_InternalAgentLoopOutput`（pad 后的张量）
   - ⚠️ `_agent_loop_postprocess` **是 `async def`**（[agent_loop.py:569](#R2)），必须 `await`
   - ⚠️ 必须传 `raw_prompt` kwarg —— 内部 line 571 用 `kwargs["raw_prompt"]` 写到 `output.extra_fields`；我们 env 自生 prompt 可传 `None`
3. **`packer._postprocess(internal_list, input_non_tensor_batch=prompts.non_tensor_batch)`** → `DataProto`
   - ⚠️ 第二个参数 `input_non_tensor_batch` **自动透传** uid + 其他 non_tensor 字段；**不要**再手动 `dp.non_tensor_batch["uid"] = ...`
   - 透传发生在 [agent_loop.py:833-834](#R2)：`if self.reward_loop_worker_handles is None and input_non_tensor_batch:` — 双前提

**实现要点**：

```python
# Cache in __init__ — packer is stateless after construction (5 attrs are self.* pointers).
self._packer = self._build_packer()

# In _build_packer:
packer = AgentLoopWorker.__new__(AgentLoopWorker)
packer.tokenizer = self.model_config.tokenizer        # set in §9.1 after omega_conf_to_dataclass
packer.processor = self.model_config.processor
packer.rollout_config = self.rollout_config
packer.model_config = self.model_config
packer.reward_loop_worker_handles = None              # critical — see above
return packer

# In _pack_dataproto:
internal = await asyncio.gather(
    *[self._packer._agent_loop_postprocess(o, raw_prompt=None) for o in outputs]
)
dp = self._packer._postprocess(list(internal), input_non_tensor_batch=prompts.non_tensor_batch)
```

单测（D2.4）会暴露缺哪个 attr — 缺什么补什么。但上面 5 条已是 0.7.1 实证清单。

### 9.4 Conversation → HF chat messages 转换（不能省）

我们的 [`protocol.MessageContent`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) 是 `{type: "text"|"image", text: str | None, image: np.ndarray | None}`，HF processor 期望 chat-template 格式：

```python
messages = [
    {"role": "system",    "content": [{"type": "text", "text": "..."}]},
    {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": "..."}]},
    {"role": "assistant", "content": [{"type": "text", "text": "..."}]},
]
images = [PIL.Image, PIL.Image, ...]   # passed separately to processor / apply_chat_template
```

差异点：(1) image 在 HF 端是占位（无 ndarray），实际像素走 `images=[...]` 单独 kw；(2) `np.uint8 (H,W,3)` 必须 `PIL.Image.fromarray` 转 PIL。

需要一个 ~25 LoC 的纯函数 helper（放 `verl_runner.py` 文件内即可，无需独立模块）：

```python
def _conv_to_hf(conv: Conversation) -> tuple[list[dict], list[PIL.Image.Image]]:
    """SpatialGym Conversation -> (HF chat messages, ordered PIL images)."""
    messages: list[dict] = []
    images: list[PIL.Image.Image] = []
    for msg in conv:
        content: list[dict] = []
        for c in msg.content:
            if c.type == "text":
                content.append({"type": "text", "text": c.text})
            elif c.type == "image":
                content.append({"type": "image"})
                images.append(PIL.Image.fromarray(c.image))
        messages.append({"role": msg.role, "content": content})
    return messages, images
```

`_tokenize_convo` / `_tokenize_last_user` 两个 helper 内部都先调它。

### 9.5 易错点（写错会跑挂）

| # | 易错点 | 缓解 |
|---|---|---|
| 1 | `AgentLoopManager.__init__` / `create` 签名固定 4 kw | §9.1 严格匹配 |
| 2 | `AgentLoopOutput` **不在** `verl.experimental.agent_loop` package `__all__` | 从 `.agent_loop` 子模块 import |
| 3 | parent `__init__` 已设 `self.model_config` 为 raw DictConfig；`.tokenizer` 不能直接访问 | §9.1 加一行 `omega_conf_to_dataclass` 转换 |
| 4 | `_agent_loop_postprocess` 是 `async def`，调时必须 `await`（同步调返回 coroutine） | §9.3 用 `asyncio.gather` |
| 5 | `_agent_loop_postprocess` 要求 `raw_prompt` kwarg；缺则 `KeyError` | §9.3 传 `raw_prompt=None` |
| 6 | `_postprocess(inputs, input_non_tensor_batch=...)` 第二参自动透传 uid；手动覆写会重复 | §9.3 直接传 `prompts.non_tensor_batch` |
| 7 | tokenizer / processor **不在** `worker_group`（它是 `RayWorkerGroup`，无此属性）| §9.1 走 `model_config` |
| 8 | `vec_env` 注入只能走 `_INJECT` 共享 dict | §9.2 |
| 9 | `position_ids` 多模态是 `[N, 4, P+R]`（mrope）；`multi_modal_inputs` 是 `np.object_` of dict | §9.3 借用 verl helper，免操心 |
| 10 | `image_data=[PIL.Image]` 必须 PIL；np.uint8 (H,W,3) 要 `Image.fromarray` 转 | §9.4 `_conv_to_hf` helper 内做 |
| 11 | turn 0 含 2 图，turn ≥1 含 1 图 | 簿记分两接口记 (I4) |
| 12 | stub packer 漏 `reward_loop_worker_handles = None` → `_compute_score` `AttributeError`；设为非 None → uid 透传被短路 | §9.3 显式设 None |
| 13 | `AgentLoopOutput.multi_modal_data` 是 `Optional[dict]`；None 时 `_compute_multi_modal_inputs` 在 `output.multi_modal_data.get("images")` 处 NPE | 每个 rollout 强制设 `multi_modal_data={"images": [...]}` |
| 14 | config 路径：FQN 注入读的是 `actor_rollout_ref.rollout.agent.agent_loop_manager_class`，不是 `rollout.agent.X` | §8.0 套 verl ppo_trainer.yaml |
| 15 | `tensor_model_parallel_size`（不是 `tensor_parallel_size`）— [rollout.py:168](#R1) 字段名 | §8.2 已修正 |
| 16 | `norm_adv_by_std_in_grpo=true` + 二值 reward → 小 group σ→0 被 ε=1e-6 救但 advantage 偏大 | E1 跑出来不稳再改 false |
| 17 | weight-sync 重置 KV cache → multi-turn prefix cache 丢 | verl 行为；MVP 不优化（Phase 1 sglang 时看）|
| 18 | `max_prompt_length=4096` + 20 turn × 多图可能截断 | D3 出 traceback 再调；不要静默截断 |

---

## 10. 开工前 pre-flight

写 verl 集成代码之前先把这 4 步打勾。任何一项 fail 都先解掉再继续 — 失败会在 D2 阶段以更难诊断的方式爆出来。

- [x] **P1 verl + vllm + flash-attn 装在 `spatial_gym`** — `verl 0.7.1` + `vllm 0.11.0` + `flash-attn 2.8.3` 已验（版本理由 → [package-versions.md](package-versions.md)）
  ```bash
  python -c "import verl, vllm, flash_attn; print(verl.__version__, vllm.__version__, flash_attn.__version__)"
  ```
  期望：`0.7.1 0.11.0 2.8.3`。失败 → 重做 [README §A5](README.md#a--本地自检无-gpu已完成)。

- [x] **P2 30 个 unit test 全过**（确认我们没动 verl-free 模块）
  ```bash
  cd SpatialGym_RLTraining && pytest tests/ -v
  ```
  期望：`30 passed`。失败 → 哪个测红查 [README §附录 测试盘点](README.md#附录--测试盘点)。

- [x] **P3 import sanity（D2.0 扩展版）** — 提前暴露 [§9.5](#95-易错点写错会跑挂) #2 / #4 / #5
  ```bash
  python -c "
  from verl.experimental.agent_loop import AgentLoopManager, AgentLoopWorker, AsyncLLMServerManager
  from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
  from verl.utils.chat_template import apply_chat_template
  from verl.utils.config import omega_conf_to_dataclass
  from verl.utils.ray_utils import auto_await
  from verl.trainer.main_ppo import run_ppo
  from verl.trainer.ppo.ray_trainer import RayPPOTrainer
  from verl.workers.config import HFModelConfig
  import inspect
  assert inspect.iscoroutinefunction(AgentLoopWorker._agent_loop_postprocess), 'must be async'
  print('ok')"
  ```

- [ ] **P4 真 env K×B 不变式**（[README §C1](README.md#c--真-env-上验-grpo-不变式需-gpu--applauncher)） — 需 GPU + AppLauncher
  写 ~10 行 AppLauncher 脚本：`make_vlm_env(num_variations=2, num_repeats=4).reset()` → 断 `obs["text"][0:4]` 全等、`obs["text"][4] != obs["text"][0]`。

- [x] **P5 config 结构合法**（验 [§8](#8-config-改动) 是否套对 verl base）
  ```bash
  cd SpatialGym_RLTraining && python -c "
  from spatial_gym.train.hydra_decorator import hydra_train_config
  from omegaconf import OmegaConf
  @hydra_train_config(config_name='grpo_mental_rotation')
  def f(cfg):
      assert 'actor_rollout_ref' in cfg, 'must inherit verl ppo_trainer.yaml'
      assert cfg.actor_rollout_ref.rollout.agent.agent_loop_manager_class.endswith('SpatialGymAgentLoopManager')
      assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
      assert cfg.algorithm.adv_estimator == 'grpo'
      print('ok')
  f()"
  ```
  Fail → 8.0.1 的 `pkg://verl.trainer.config` searchpath 没生效 / Hydra 找不到 `ppo_trainer` → 改 decorator 走 multi-source compose（[§8.0.1 备选方案](#801-入口装饰器搜索路径扩展保留-hydra_train_config-风格)）。

> 可选：跑 verl 自带 multi-turn demo（`verl/examples/agent_loop/`）— 能进一步隔离 "verl 装坏" vs "我们写错"，不是必做但出问题时省时间。

---

## 11. D2 实施 checklist

> 每条独立可验，按顺序执行。失败按 [systematic-debugging] skill 回上一步找根因；不要 try/except 绕过。

- [x] **D2.0 config 套 verl ppo_trainer.yaml** ([§8.0](#80-必须套用-verl-ppo_traineryaml-作为-base))
  - 产物：`configs/grpo_mental_rotation.yaml` `defaults:` 链入 `pkg://verl.trainer.config` + `ppo_trainer` base；`configs/_base/grpo_base.yaml` 保留 SpatialGym 的 `env:` / `train:` / `wandb:`，其余继承
  - 验收：[§10 P5](#10-开工前-pre-flight) 已过

- [x] **D2.1 占位 dataset**
  - 产物：[`scripts/verl/build_stub_dataset.py`](../../SpatialGym_RLTraining/scripts/verl/build_stub_dataset.py) + `data/stub_K4.parquet`
  - 验收：`python -c "import pandas; print(pandas.read_parquet('data/stub_K4.parquet'))"` 看到 4 行

- [x] **D2.2 manager 骨架（可 import + 实例化）**
  - 产物：`SpatialGymAgentLoopManager` class，`__init__` + `_init_agent_loop_workers` 完成；`verl_runner.main` 在 `run_ppo(cfg)` 之前写 `_INJECT`
  - 验收：A3 isolation 不变（`spatial_gym.train` 顶层 import 不拉 verl/Isaac）

- [x] **D2.3 tokenization helpers**
  - 产物：[`verl/tokenization.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/tokenization.py) — `conv_to_hf` + `tokenize_convo` + `tokenize_last_user`（薄包 `apply_chat_template`）
  - 验收：60 LoC <100 目标线

- [x] **D2.4 DataProto packing（借用 worker [§9.3](#93-dataproto-packing--借用-verl-不抄)）**
  - 产物：`_to_agent_loop_output` + `_build_packer`（5 个 attr 全到位含 `reward_loop_worker_handles=None`）+ `_pack_dataproto`
  - 验收：包 stateless 之后 cache 一次

- [x] **D2.5 multi-turn loop** — code 完成 ([`verl/manager.py:generate_sequences`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/manager.py)，§4 流程完整落地；A3 / 30 unit tests / P3 / P5 都过)
  - 产物：`generate_sequences` 实现完整（§4 流程 + I1–I5 不变式注释明示）+ 末尾 `wandb_logger(prompts, _pack_rollouts(...), images)` 调用

- [ ] **D2.5-run 5-step dry run（deferred — 需 GPU + Qwen3-VL-2B 权重）**
  - 命令：`python scripts/verl/train_grpo.py --task SpatialGym-MentalRotation-v0 --train_config grpo_mental_rotation --headless trainer.total_training_steps=5`
  - 验收：5 gradient step 完成 + reward / loss / KL 进 log
  - traceback 走 systematic-debugging skill；不要 try/except 绕过

- [ ] **D2.6 100-step 曲线**（≡ [README §E1](README.md#e--第一条-curve)）
  - 命令：上面 + `trainer.total_training_steps=100`
  - 验收：reward 有上升趋势 → Phase 0 收官

---

## 12. Wandb rollout logging

verl 默认 `logger: ["console","wandb"]` 已经把 scalar 训练曲线推上 wandb；不够的是 multi-turn / VLM 的 trajectory 富信息（per-turn / parsed_action / image）。我们在 manager 末尾挂一个共享 hook，复用 [`train/wandb_logging.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/wandb_logging.py) — 同一个函数 train 路径和 eval 路径都用。

### 12.1 流程

`generate_sequences` 末尾（pack 之前）：

1. 把 `bookkeeping` 现场打包成 `list[Rollout]`（[`rollout_collector.Rollout`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/rollout_collector.py) — eval 路径同款 dataclass）
2. 从 `prompts.meta_info` 读 `global_steps`（[ray_trainer.py:1311](#R6) 训练路径 / [:539](#R6) 验证路径都会塞）+ `validate` 标志位 → 决定 `prefix="train"|"val"`
3. 调 `log_rollouts(rollouts, step=..., images_per_rollout=..., prefix=..., log_tables=...)`
   - **scalars 永远 log**（cheap：6 个标量）：success_rate / mean_turns / max_turns / mean_reward / format_failure_rate / success_at_first
   - **tables 按 `train.log_table_freq` 节流**（default `5` → 每 5 个 step 一份 snapshot）：turn-level table + trajectory-level table (含 first/last `wandb.Image`)
4. trajectory table 用 `max_per_group=1` 守住每个 variation 只采样 1 个 rollout → K 行而不是 K×B 行，wandb 不会爆

### 12.2 复用规则（强约束）

- **不动 verl scalar logger**：verl `Tracking` 已经把 loss / KL / advantage 等推 wandb，我们只补 rollout-level 富信息
- **不写本地 trajectory dump**：要 text 的话直接开 `trainer.rollout_data_dir`，verl 自带；本地不存图（保证训练机磁盘干净 + 隐私）
- **wandb 是 hard dependency**：`import wandb` 在函数内部 lazy，eval 侧没装也能 import `summarize_rollouts`
- **train 与 eval 共用 schema**：`log_rollouts(rollouts, prefix=...)`，eval 路径下游脚本（`scripts/eval_*.py` Phase 1）直接复用

### 12.3 配置开关

SpatialGym 的 logging 配置走顶层 `wandb:` block — **train 和 val 共用**，由 [`logging_hook.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/logging_hook.py) 根据 `prompts.meta_info["validate"]` 自动分 panel prefix（`train/*` vs `val/*`）：

```yaml
# configs/_base/grpo_base.yaml
wandb:
  log_table_freq: 5            # turn + first/last-image tables (cheap)
  log_table_max_envs: 4        # rows per table; variation-diverse pick
  save_artifact_freq: 0        # >0: full per-image gallery every N steps (heavy)
```

一一对应 [`WandbLoggerCfg` dataclass](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/logging_hook.py)；`verl_runner.main` 用 `WandbLoggerCfg(**OmegaConf.to_container(cfg.wandb))` 物化，再 wrap 成 `WandbRolloutLogger` 通过 `_INJECT["wandb_logger"]` 传给 manager — manager **不见 raw 配置**。

| 字段 | 默认 | 说明 |
|---|---|---|
| `trainer.logger` | `["console","wandb"]`（继承 verl base） | 切 swanlab / trackio / mlflow：改成 `["console","swanlab"]` 等 |
| `wandb.log_table_freq` | `5` | turn + trajectory table（含 first/last image）的 step 间隔；0 → 完全不 log table（只 scalars） |
| `wandb.log_table_max_envs` | `4` | table 最多多少行 — `select_diverse` 一个 variation 取 1 个 rollout；mirror eval `--log_image_envs` |
| `wandb.save_artifact_freq` | `0` | >0：每 N step push 一份 **per-image gallery**（每张图一行）；用来全量复盘，跑大 run 时不要开太密 |
| `trainer.log_val_generations` | `0` | verl 原生 val table（input/output/score 纯文本）— 跟我们的 trajectory table 互补 |
| `trainer.rollout_data_dir` | `null` | 开 → 每 step 写 `step_{n}.jsonl`（text only）。Phase 1 接 `scripts/analyze.py` 风格的离线分析 |

### 12.4 关键不变式

| # | 内容 | 由谁守 |
|---|---|---|
| L1 | wandb 没起 → `log_rollouts` 静默 no-op（不抛） | [`wandb_logging.log_rollouts`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/wandb_logging.py) `wandb.run is None` 短路 |
| L2 | table 行数 ≤ `log_table_max_envs`，且 variation-diverse | `select_diverse` 优先一个 variation 选 1 个 rollout |
| L3 | `raw_text` 截 400 字符 | `RAW_TEXT_MAX_CHARS` 常量 |
| L4 | train 与 val panel 不串台 | `prefix` 由 `prompts.meta_info["validate"]` 推导 |
| L5 | logging logic 不写进 manager — 只留 invocation | manager 只调一个 callable (`self.wandb_logger(prompts, rollouts, images)`)；step/prefix/cadence 判定在 [`verl/logging_hook.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl/logging_hook.py)，公式聚合 / table 构造在 [`wandb_logging.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/wandb_logging.py) |

### 12.5 三层分工

```
verl_runner.main()
    │
    │  build WandbLoggerCfg + WandbRolloutLogger
    ▼
SpatialGymAgentLoopManager._INJECT["wandb_logger"]
    │
    │  generate_sequences end:
    │     self.wandb_logger(prompts, self._pack_rollouts(...), images)
    ▼
verl/logging_hook.py  WandbRolloutLogger.__call__       ← gating (verl-aware)
    │  reads meta_info → step / prefix / cadence
    ▼
wandb_logging.py  log_rollouts(...)                     ← formatting (verl-free)
    │  summarize_rollouts + build_turn_table + build_trajectory_table + build_image_gallery_table
    ▼
wandb.log(...)                                          ← actual push
```

每层职责互斥：

| 层 | 文件 | 知道 |
|---|---|---|
| 调用点 | `verl/manager.py` | `_RolloutTokens` / `AgentLoopOutput` / 怎么打包 `Rollout` |
| 适配 | `verl/logging_hook.py` | verl `DataProto.meta_info` schema / cadence 语义 |
| 渲染 | `wandb_logging.py` | wandb 表格列 / 聚合公式 / `select_diverse` |

manager 拿不到 raw 配置 — 只拿到一个 callable。换 logging 后端（mlflow / swanlab / 自家）只动 `logging_hook.py` + `wandb_logging.py`，manager 不动。

### 12.6 为什么 invocation 不能搬出 manager

理想是 verl 自己那套 — [`RayPPOTrainer.fit()`](../../miniconda3/envs/spatial_gym_rl/lib/python3.11/site-packages/verl/trainer/ppo/ray_trainer.py) 在 line 1241 起 `Tracking` 实例，从 trainer 调 `logger.log(...)`，manager 只产 `DataProto`。

但 verl 0.7.1 在 `generate_sequences` 返回后**没有 trainer-side callback** 能消费 rollout 富信息（per-turn / parsed_action / image）— 这些字段进了 `DataProto.batch["responses"]` 的 token id 后再 decode 已经丢了 turn 边界。三个候选：

| 方案 | 评价 |
|---|---|
| **A：manager 调 logger callable（当前）** | ✅ manager.py 多 ~5 行 invocation；3 层分工见 §12.5 |
| B：subclass `RayPPOTrainer` | ❌ 违反 [§3](#3-现有代码改动基本不需要) "不动 trainer" |
| C：stash 数据到 `DataProto.meta_info` 等下游消费 | ❌ 死路 — verl 没暴露 callback |

---

## 13. Eval-only

verl 原生支持 `trainer.val_only=true`（[ray_trainer.py:1263](#R6) — 进 `_validate()` 一次后直接 return）。我们 K×B env 路径需要补一个 config 对齐 + 一个 assert。

### 13.1 用法

```bash
python scripts/verl/train_grpo.py --train_config grpo_mental_rotation --headless \
    trainer.val_only=true trainer.val_before_train=true
```

走 `_validate()` 一次（按 `data.val_files` 跑），不更新权重。wandb panel 走 `val/*` prefix（见 §12.1）。

### 13.2 K×B 对齐

`_validate()` 按 `rollout.val_kwargs.n` repeat test batch（[ray_trainer.py:524-526](#R6)），**不是** `rollout.n`。如果 `val_kwargs.n=1`（verl base default）→ test batch 只 repeat 1 次 → manager 收到 K 行但 env 有 K×B 槽 → 形状对不上必挂。

→ `_base/grpo_base.yaml` 已 pin：
```yaml
actor_rollout_ref:
  rollout:
    val_kwargs:
      n: ${env.num_repeats}
      do_sample: false
      temperature: 0
```

`verl_runner.main` 同时 assert `env.num_repeats == rollout.n == val_kwargs.n`，任一漂移启动即报。

### 13.3 不写独立入口

不新建 `scripts/verl/eval_grpo.py`；一行 CLI 比一份脚本更简单（CLAUDE.md "don't add abstractions beyond what the task requires"）。`val_only=true` 这条路径与 train 路径共享：vec_env / manager / wandb hook / `_pack_dataproto` 全部复用。

---

## References

### verl v0.7.1 源码

Pinned commit [`bec9ef74`](https://github.com/volcengine/verl/tree/bec9ef74768dd201881cd4e54cd0385e87caae27)。本地装在 `~/miniconda3/envs/spatial_gym_rl/lib/python3.11/site-packages/verl/`。

- <a id="R1"></a>**R1** [`verl/workers/config/rollout.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/workers/config/rollout.py) L71-78 — `AgentLoopConfig.agent_loop_manager_class` 字段
- <a id="R2"></a>**R2** [`verl/experimental/agent_loop/agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/agent_loop.py)
   - L57-87 `GlobalRequestLoadBalancer`（sticky session）
   - L135-166 `AsyncLLMServerManager.generate`（async-only，含 `image_data`）
   - L177-199 `AgentLoopOutput` Pydantic schema
   - L392-490 `AgentLoopWorker.__init__`（tokenizer/processor 来源参考）
   - L419-422 `AsyncLLMServerManager` 在 worker 内的构造模式
   - L521-528 `AgentLoopWorker.generate_sequences` per-row coroutine（**bypass**）
   - L569 `_agent_loop_postprocess`（借用）
   - L693-757 `_compute_multi_modal_inputs` / `_compute_position_ids`（借用）
   - L789-877 `_postprocess` → DataProto（借用）
   - L902-1096 `AgentLoopManager`（**继承**）
   - L915-926 parent `__init__` 签名（4 kw）
   - L936-950 `create` classmethod + `@auto_await` 模式
   - L999-1021 `_init_agent_loop_workers`（**我们 skip**）
   - L1029-1054 parent `generate_sequences`（我们 override）
- <a id="R3"></a>**R3** [`verl/utils/chat_template.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/chat_template.py) L53 — `apply_chat_template`（直接 import）
- <a id="R3a"></a>**R3a** [`verl/utils/config.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/config.py) L23 — `omega_conf_to_dataclass`（把 raw DictConfig 转目标 dataclass）
- <a id="R4"></a>**R4** [`verl/utils/ray_utils.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/ray_utils.py) L97 — `auto_await` decorator
- <a id="R5"></a>**R5** [`verl/trainer/ppo/ray_trainer.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/ppo/ray_trainer.py) L824-826 — FQN 解析点 `load_class_from_fqn`
- <a id="R6"></a>**R6** 同 R5 L838-843 — trainer 调点（固定 4 kw）；L1303-1313 — uid 生成 + `batch.repeat(n, interleave=True)`
- <a id="R7"></a>**R7** [`verl/trainer/ppo/core_algos.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/ppo/core_algos.py) L268-331 — `compute_grpo_outcome_advantage`
- <a id="R8"></a>**R8** [`verl/utils/dataset/rl_dataset.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/dataset/rl_dataset.py) L348-369 — `RLHFDataset.__getitem__` 行格式
- <a id="R9"></a>**R9** [`verl/trainer/config/ppo_trainer.yaml`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/config/ppo_trainer.yaml) — verl base config，定义 `actor_rollout_ref.*` / `algorithm.*` / `data.*` / `reward.*` / `trainer.*` 顶层 schema（§8 套用作为继承点）
- <a id="R10"></a>**R10** [`verl/trainer/main_ppo.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/main_ppo.py) — `run_ppo(cfg)` 入口（do ray init / validate_config / migrate_legacy_reward_impl 再实例化 `RayPPOTrainer`）；`SpatialGymAgentLoopManager.main()` 复用它
- 参考 [`single_turn_agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/single_turn_agent_loop.py) — `server_manager.generate` 用法范例
- 参考 [`tool_agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/tool_agent_loop.py) L163-378 — multi-turn 状态机参考（mask 累积模式）

### verl 文档 / 教程

- **Agent Loop 概念页**：<https://verl.readthedocs.io/en/latest/advance/agent_loop.html>（注：教程聚焦 `AgentLoopBase`；我们的方案是 `AgentLoopManager`，**以源码为准**）
- **GRPO 算法说明**：<https://verl.readthedocs.io/en/latest/algo/grpo.html>
- **vLLM rollout 配置**：<https://verl.readthedocs.io/en/latest/perf/vllm.html>

### SpatialGym 内部文档

- [README.md](README.md) — orientation + Phase 0 step-by-step（本文档对应 §D）
- [architecture.md](architecture.md) — 顶层架构决策 + 目录布局 + 依赖图
- [roadmap.md](roadmap.md) — Phase 1+ + verl pin + external references

### SpatialGym 接入点（按文件）

| 文件 | 关键 |
|---|---|
| [base_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/base_env.py) | L58 / L66：`num_envs=K×B` / `_variation_ids = env_id // num_repeats` |
| [vlm_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/vlm_env.py) | L144 / L153 / L196-202：text→tensor sanitize / `active_mask` 单调 / image extract |
| [protocol.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) | `Conversation` / `init_conversation` / `append_*` / `make_turn_record` |
| [gym_adapter.py](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/gym_adapter.py) | `SpatialGymVecEnv`（K / B / variation_id / system_prompt / null_action） |
| [reward.py](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/reward.py) | `TrainRewardCfg` + `compute_trajectory_reward`（manager 复用，不动） |
| [rollout_collector.py](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/rollout_collector.py) | 非 verl 路径；manager 不调，仅参考 multi-turn loop 结构（L88-113） |
| [mental_rotation_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym/figural/mental_rotation/mental_rotation_env.py) | L259-333：Phase 0 target task |
