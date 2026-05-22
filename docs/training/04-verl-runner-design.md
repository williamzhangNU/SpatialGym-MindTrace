# verl Runner 设计（Phase 0 D 阶段）

> 目标：把 [verl_runner.py](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) 的占位实现落地为 `SpatialGymAgentLoopManager`。
> Pin：**verl v0.7.1** ([commit `bec9ef74`](https://github.com/volcengine/verl/tree/bec9ef74768dd201881cd4e54cd0385e87caae27))，本地装在 conda env `spatial_gym_rl` 的 `verl/` site-package。
> 状态：design v5（2026-05-22），所有 verl API 引用已二次对核本地装好的 0.7.1 源码（修正 5 处与真实 API 不符之处）。
> **当前进度**：B/C 阶段未做 → 见 [§10 开工前 pre-flight](#10-开工前-pre-flight)；D2 未开工 → 见 [§11 D2 实施 checklist](#11-d2-实施-checklist)。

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
| **新建** | `scripts/build_stub_dataset.py` | 生成 K 行占位 parquet（verl trainer 硬要 `data.train_files`） |
| **新建** | `data/stub_K{K}.parquet` | 上面脚本的产物（gitignore） |
| **修改** | [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | 占位 `main()` → 完整 `SpatialGymAgentLoopManager` + `main()` |
| **修改** | `configs/_base/grpo_base.yaml` | + `data` / `algorithm`，✎ `rollout` / `actor`（[§8](#8-config-改动)） |
| **不动** | `gym_adapter.py` / `reward.py` / `rollout_collector.py` / `vlm_env.py` / `mental_rotation_env.py` 等 | verl-free 边界由 [A3 测试](01-phase0-checklist.md#a-本地自检无-gpu) 守 |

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

### 2.2 [ours] 自己写（≤ 100 LoC）

- multi-turn lockstep loop（[§4](#4-多-turn-执行流程)）
- per-rollout token 簿记（一个 dataclass）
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
| **verl 集成（本文档目标）** | 同上 | [`verl_runner.py`](../../SpatialGym_RLTraining/source/spatial_gym_train/spatial_gym/train/verl_runner.py) | 唯一 import verl 的文件 |
| 入口脚本 | `SpatialGym_RLTraining/scripts/` | [`train_grpo.py`](../../SpatialGym_RLTraining/scripts/train_grpo.py) | AppLauncher → task register → `verl_runner.main` |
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

新建 `scripts/build_stub_dataset.py`：argparse 收 `--K --out`，pandas DataFrame → parquet。< 30 LoC，无 verl / Isaac 依赖。

### 7.3 K × B × `rollout.n` 硬约定（启动时 assert）

```
data.train_batch_size == env.num_variations == K
rollout.n             == env.num_repeats    == B
→ env.num_envs        == K×B                # 与 verl batch 完全对齐
```

---

## 8. Config 改动

`configs/_base/grpo_base.yaml`（⊕ 新增 ✎ 修改）：

```yaml
# ⊕ 占位 dataset（§7）
data:
  train_files: data/stub_K4.parquet
  val_files:   data/stub_K4.parquet
  train_batch_size: ${env.num_variations}
  max_prompt_length:   4096
  max_response_length: 512
  image_key: images                       # 占位；env 自传图

# ⊕ GRPO advantage（§6）
algorithm:
  adv_estimator: grpo                     # 默认是 gae
  norm_adv_by_std_in_grpo: true
  use_kl_in_reward: false                 # KL 走 actor loss

# ✎ rollout
rollout:
  backend: vllm
  mode: async                             # ⊕ v0.7.1 only
  tensor_parallel_size: 1
  response_length: 256
  prompt_length:   4096
  temperature: 1.0
  n: ${env.num_repeats}                   # ⊕ B；verl 自动 repeat
  agent:
    agent_loop_manager_class: spatial_gym.train.verl_runner.SpatialGymAgentLoopManager  # ⊕ FQN 注入
    num_workers: 1                        # ⊕ 占位；我们 bypass worker

# ✎ actor（已有 model/optim/grpo；补 KL）
actor:
  use_kl_loss: true                       # ⊕
  kl_loss_coef: ${actor.grpo.kl_coef}
  kl_loss_type: low_var_kl                # ⊕
```

---

## 9. 实现要点（4 个非显然的约束）

不贴 code skeleton — 写 code 时按 [§2 复用清单](#2-verl-用了什么我们写了什么) + [§4 不变式](#4-多-turn-执行流程) 即可。下面只标 4 个写错了会跑挂的点。

### 9.1 Manager lifecycle

trainer 在 [ray_trainer.py:838](#R6) 调 `cls.create(config, worker_group, rollout_resource_pool, reward_loop_worker_handles)` — **只这 4 个 kw**。我们 override `create()`：
- 先 `await super()._initialize_llm_servers()` 起 vLLM replicas（设 `self.rollout_replicas` / `self.server_handles` / `self.server_addresses`）
- 再 `await super()._init_global_load_balancer()`（设 `self.global_load_balancer`）
- **skip** `_init_agent_loop_workers`（我们不要 worker actor）；为安全设 `self.agent_loop_workers = []`
- 自己 new `self.server_manager = AsyncLLMServerManager(self.config, list(zip(self.server_addresses, self.server_handles)), load_balancer_handle=self.global_load_balancer)` 给 driver 端用（parent **不设** `self.server_manager`，只有 worker 自己设）

`__init__` 签名必须**严格匹配** parent 的 4 个 kw（[agent_loop.py:915](#R2)），不能带 `**kwargs`。**parent `__init__` 已经调过 `_get_rollout_and_model_config(config)`**（line 921），把 `self.rollout_config` / `self.model_config` 设为 raw DictConfig。我们**只需** `self.model_config = omega_conf_to_dataclass(self.model_config, HFModelConfig)` 转 dataclass，然后 `.tokenizer` / `.processor` 才可访问（worker 在 [line 432](#R2) 是这么做的）。

> tokenizer/processor **不在** `worker_group`（它是 `RayWorkerGroup`，没这俩属性）。

### 9.2 vec_env 注入

trainer 调点固定 4 kw，**没有口子**塞 `vec_env`。解：`main()` 在 `RayPPOTrainer(...)` 实例化前往 class 写一份共享 dict（`SpatialGymAgentLoopManager._INJECT = {"vec_env": ..., "train_reward_cfg": ..., "max_turns": ...}`）；`__init__` 从这个 dict 读。

弱点：process-global 共享 — Phase 0 单 task 不冲突；Phase 3 多 task 改 per-task Ray actor scope（标 `TODO(Phase 3)`）。monkey-patch / fork trainer 都更糟。

### 9.3 DataProto packing — 借用 verl，不抄

verl `AgentLoopWorker._postprocess` 和 helper 实际只依赖 `tokenizer` / `processor` / `rollout_config` / `model_config` 4 个 attr，**跟 Ray actor / trace / reward worker 全无关**。

**流程**（注意 async 边界）：

1. 我们构造 `AgentLoopOutput`（per rollout）
2. **`await` `packer._agent_loop_postprocess(output, raw_prompt=None)`** → `_InternalAgentLoopOutput`（pad 后的张量）
   - ⚠️ `_agent_loop_postprocess` **是 `async def`**（[agent_loop.py:569](#R2)），必须 `await`
   - ⚠️ 必须传 `raw_prompt` kwarg —— 内部 line 571 用 `kwargs["raw_prompt"]` 写到 `output.extra_fields`；我们 env 自生 prompt 可传 `None`
3. **`packer._postprocess(internal_list, input_non_tensor_batch=prompts.non_tensor_batch)`** → `DataProto`
   - ⚠️ 第二个参数 `input_non_tensor_batch` **自动透传** uid + 其他 non_tensor 字段；**不要**再手动 `dp.non_tensor_batch["uid"] = ...`

**实现要点**：
- `packer = AgentLoopWorker.__new__(AgentLoopWorker)` 拿未初始化实例
- 手动 setattr `tokenizer` / `processor` / `rollout_config` / `model_config`
- `internal = await asyncio.gather(*[packer._agent_loop_postprocess(o, raw_prompt=None) for o in outputs])`
- `dp = packer._postprocess(list(internal), input_non_tensor_batch=prompts.non_tensor_batch)`

单测会暴露缺哪个 attr（D2.4）— 缺什么补什么。

### 9.4 易错点（写错会跑挂）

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
| 10 | `image_data=[PIL.Image]` 必须 PIL；np.uint8 (H,W,3) 要 `Image.fromarray` 转 | tokenization helper 内做 |
| 11 | turn 0 含 2 图，turn ≥1 含 1 图 | 簿记分两接口记 (I4) |
| 12 | `norm_adv_by_std_in_grpo=true` + 二值 reward → 小 group σ→0 被 ε=1e-6 救但 advantage 偏大 | E1 跑出来不稳再改 false |
| 13 | weight-sync 重置 KV cache → multi-turn prefix cache 丢 | verl 行为；MVP 不优化（Phase 1 sglang 时看）|
| 14 | `max_prompt_length=4096` + 20 turn × 多图可能截断 | D3 出 traceback 再调；不要静默截断 |

---

## 10. 开工前 pre-flight

写 verl 集成代码之前先把这 4 步打勾。任何一项 fail 都先解掉再继续 — 失败会在 D2 阶段以更难诊断的方式爆出来。

- [ ] **P1 verl 装在 `spatial_gym_rl`**
  ```bash
  python -c "import verl, vllm; print(verl.__version__, vllm.__version__)"
  ```
  期望：`0.7.1 <vllm-version>`。失败 → 重做 [A5](01-phase0-checklist.md#a-本地自检无-gpu)。

- [ ] **P2 22 个 unit test 全过**（确认我们没动 verl-free 模块）
  ```bash
  cd SpatialGym_RLTraining && pytest tests/ -v
  ```
  期望：`22 passed`。失败 → 哪个测红查 [01-phase0-checklist §附录 B](01-phase0-checklist.md#附录-b--测试盘点a2-失败时查表)。

- [ ] **P3 import sanity（D2.0 扩展版）** — 提前暴露 [§9.4](#94-易错点写错会跑挂) #2 / #4 / #5
  ```bash
  python -c "
  from verl.experimental.agent_loop import AgentLoopManager, AgentLoopWorker, AsyncLLMServerManager
  from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, _get_rollout_and_model_config
  from verl.utils.chat_template import apply_chat_template
  from verl.utils.config import omega_conf_to_dataclass
  from verl.utils.ray_utils import auto_await
  from verl.trainer.ppo.ray_trainer import RayPPOTrainer
  import inspect
  assert inspect.iscoroutinefunction(AgentLoopWorker._agent_loop_postprocess), 'must be async'
  print('ok')"
  ```

- [ ] **P4 真 env K×B 不变式**（[01-phase0-checklist §C1](01-phase0-checklist.md#c-真-env-上验-grpo-不变式)） — 验 [§6](#6-grpo-分组uid--variation_id-但等价) uid 位置对齐前提
  写 ~10 行 AppLauncher 脚本：`make_vlm_env(num_variations=2, num_repeats=4).reset()` → 断 `obs["text"][0:4]` 全等、`obs["text"][4] != obs["text"][0]`。

> 可选：[01-phase0-checklist §B1](01-phase0-checklist.md#b-验-verl-自身能跑) — 跑 verl 自带 multi-turn demo。能进一步隔离 "verl 装坏" vs "我们写错"，不是必做但出问题时省时间。

---

## 11. D2 实施 checklist

> 每条独立可验，按顺序执行。失败按 [systematic-debugging] skill 回上一步找根因；不要 try/except 绕过。

- [ ] **D2.1 占位 dataset**
  - 产物：`scripts/build_stub_dataset.py`（§7.2）+ `data/stub_K4.parquet`
  - 验收：`python -c "import pandas; print(pandas.read_parquet('data/stub_K4.parquet'))"` 看到 4 行

- [ ] **D2.2 manager 骨架（可 import + 实例化）**
  - 产物：`SpatialGymAgentLoopManager` class，`__init__` + `create` 写完（helper 用 `...` 占位）
  - 验收：`python -c "from spatial_gym.train.verl_runner import SpatialGymAgentLoopManager; print('ok')"` 不炸
  - 单测：mock `vec_env` / `server_manager`；`_sampling_params` 输出 schema 对

- [ ] **D2.3 tokenization helpers**
  - 产物：`_tokenize_convo` / `_tokenize_last_user`（薄包 `apply_chat_template`，含 `Image.fromarray` 转换）
  - 验收：2-turn fake conversation：`len(prompt_ids) + len(response_ids) == len(input_ids)`；`len(response_mask) == len(response_ids)`

- [ ] **D2.4 DataProto packing（借用 worker [§9.3](#93-dataproto-packing--借用-verl-不抄)）**
  - 产物：`_to_agent_loop_output` + `_pack_dataproto`；stub packer setattr 完整
  - 验收：1 个 fake `AgentLoopOutput` → `dp.batch["prompts"].shape == (1, P)` / `dp.batch["responses"].shape == (1, R)` / `dp.non_tensor_batch["uid"].dtype == object`
  - 若 stub packer 抛 `AttributeError` → 补缺的 attr 到 `_build_packer`

- [ ] **D2.5 multi-turn loop + 5-step dry run**
  - 产物：`generate_sequences` 完整（§4 流程）
  - 命令：`python scripts/train_grpo.py --task SpatialGym-MentalRotation-v0 --train_config grpo_mental_rotation --headless trainer.max_steps=5`
  - 验收：5 gradient step 完成 + reward / loss / KL 进 log
  - traceback 走 systematic-debugging skill；不要 try/except 绕过

- [ ] **D2.6 100-step 曲线**（≡ [E1](01-phase0-checklist.md#e-第一条-curve)）
  - 命令：上面 + `trainer.max_steps=100`
  - 验收：reward 有上升趋势 → Phase 0 收官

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
- 参考 [`single_turn_agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/single_turn_agent_loop.py) — `server_manager.generate` 用法范例
- 参考 [`tool_agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/tool_agent_loop.py) L163-378 — multi-turn 状态机参考（mask 累积模式）

### verl 文档 / 教程

- **Agent Loop 概念页**：<https://verl.readthedocs.io/en/latest/advance/agent_loop.html>（注：教程聚焦 `AgentLoopBase`；我们的方案是 `AgentLoopManager`，**以源码为准**）
- **GRPO 算法说明**：<https://verl.readthedocs.io/en/latest/algo/grpo.html>
- **vLLM rollout 配置**：<https://verl.readthedocs.io/en/latest/perf/vllm.html>

### SpatialGym 内部文档

- [00-architecture.md](00-architecture.md) — Q1–Q4 上层决策
- [01-phase0-checklist.md](01-phase0-checklist.md) — sprint TODOs（本文档对应 §D）
- [02-directory-structure.md](02-directory-structure.md) — 模块布局 + 依赖图
- [03-references.md](03-references.md) — Phase 0 pin 理由 / 推理引擎选型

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
