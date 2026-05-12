# Dynamics 模块（FD-MC）

> 设计 / 用法见 [SpatialGym README — Forward Dynamics + Multiple Choice](../../../README.md#forward-dynamics--multiple-choice-fd-mc)。
> 调试 recipe 见 [`debugging-recipes.md`](debugging-recipes.md)；下文 "recipe #N" 均指该文件。
> **进行中**：[`../state-api-refactor.md`](../state-api-refactor.md) —— kinematic 五件套（MR / PT / SR / AC / CR）已全部按新 API 迁移：env 子类 override `step_states` 算下一状态，base lifecycle 负责 `commit_states` + render warmup；`set_states` / `get_states` 走 `StateNode.to_tensors` / `from_tensors` dict-form。剩 NovelPathDiscovery 等 env 主体补完后一次到位 + 落地 smoke 验证（recipe #1 / #3 / #10 / #11）。接入新 task 前先看那边的 API 现状。

## 1. 当前 FD-MC 端到端验证

> 这三条全部通过后再开 §2 的新 task 接入。需要 Isaac Lab 环境。

- [ ] **单步 smoke**：跑 recipe #1，`avg_reward / success_rate` 是合法浮点数、`n_invalid_envs == 0`
- [ ] **多步 path**：跑 recipe #3，`path_length=3` 时 action 字符串恰含 2 个 `→`
- [ ] **System prompt 占位符替换**：跑 recipe #10，"Action vocabulary" / "Pick exactly one" / `<answer>` 三个标记都在 system prompt 出现

## 2. 接入其他 task

> 步骤见 README "To opt a new task in"。每接入一个 task：跑 recipe #1 #2 #3 #10 通过后，再写该 task 自己的边界测试（不可达状态 / 极端输入等）。
>
> **每个新 task 都必做**：
> 1. 在 task graph 上设 `action_help`（参考 MR 的 `ACTION_HELP_TEMPLATE`：task env 与 graph 共享单一常量，避免漂移）
> 2. `parse_action` 优先用 `core/utils/answer_tag.extract_answer_tag` 解析 `<answer>` tag、失败回落 task-specific regex（base 已自动注入 `<answer>` 输出说明，task 模板不必重写）
> 3. **`sample_action` 默认从 `BaseTaskGraph` 继承**——default impl 委派给 `self.vlm_env.sample_random_action_with_tensor`（`vlm_env` 在 `BaseTaskGraph.__init__` eagerly 创建；内部 = task 的 `sample_random_action` text + 共享的 `_parse_to_row` helper，与 `_text_to_tensor` 同源），单一来源、零样板。subclass 只需 `super().__init__(env)`。
>    * **`sample_random_action` 不要返回 `done` / terminator**（约定）——random 仅用于练习 action API，episode 结束交给 `max_episode_steps` 截断。各 task 已遵循该约定。
>    * **避免 mid-episode 状态依赖**——若 task 的 random 分布需要随 step 演化（如根据已放置目标剔除已占格），FD 当前的 pre-sample 模式会全部基于 reset 时刻状态，可能采到 redundant action（env 自行处理：reject / 无效反馈即可，不影响 valid 标记）。Reset-time invariant 状态（descriptions、num_targets 等）OK。
>    * **若 random distribution 含状态依赖且不能 redundant**（如 AC 的 `reveal` 会随机改可见性 → 破坏 FD pre-sample 的确定性），就 override `sample_action`、绕开 vlm_env 的 baseline 分布。
> 4. 若 task 含"非法动作"概念（不可达 / 物理冲突），见 §3
> 5. 在 task 的 `__init__.py` 多注册一个 `SpatialGym-{Task}-FD-MC-v0` gym id，`kwargs` 加 `task_graph_entry_point` / `fd_cfg_entry_point` / `vlm_cfg_entry_point` 三件套（参考 MR 的 `__init__.py`）

待接入：

- [x] **PerspectiveTaking** — state = `(agent_az_idx, agent_el_idx)`；action = `az/el [N]`；out-of-range el 触发 `action_failed`；可选 `PerspectiveTakingNeighborDistractorSampler` 在 GT 周围按 grid 距离取硬负
- [x] **ActiveClosure** — state = `(current_view, reveal_count)`，可见性 = `ceil(nv * fraction)`，`fraction = (1 - removal_rate) + reveal_count * reveal_fraction`（无随机种子，纯按 voxel 索引顺序）；reveal 越界 → `action_failed`；FD 只 sample `reveal`（TODO：未来加入 `view N`）；`done LETTER` 是 terminator，不进 FD
- [x] **SpatialRelation** — state = `((col, row) | None, ...)` per active target；action = `place(desc, cell)`；invalid target / 重复占位触发 `action_failed`；`set_states` 不允许 unplace（None 必须对应原本就 unplaced）
- [x] **CameraRelocalization** — state = `(pos_ix, pos_iy, yaw_idx)`；action = `move_forward [N]` / `turn_*`；blocked move 触发 `action_failed`；可选 `CameraRelocalizationNeighborDistractorSampler` 在 GT 的 FOV-IoU score range 内取硬负
- [ ] **NovelPathDiscovery** — state = agent SE(2) + visited mask；action = 导航动作。**Blocked**：`novel_path_discovery_env.py` 仍是 skeleton（`_pre_physics_step` / `_get_observations` / `_reset_idx` 全是 TODO），等 env 主体补完再接 FD。

## 3. Task-side 约定（"非法动作"task 必须支持）

> MR 不需要这条（rotation 总合法、状态总会变）；其他 task 一旦有"不可达 / 物理冲突"概念就必须支持。FD wrapper 已经在等下面这个信号；env 不暴露则退化成"全部成功"。

- [x] **`info["action_failed"]: Tensor[bool]` per env** —— `_pre_physics_step` 通过 `self._step_info["action_failed"] = ...` 暴露上一步是否无效。失败**不**触发 `terminated / truncated`（episode 仍在跑），状态没推进即可。FD `_rollout_random_paths` 已 OR 进 `ever_invalid` → `valid=False` → metric 中剔除。
  - 当前已暴露：PT (out-of-range el)、SR (invalid target / 重复占位)、CR (blocked move)、AC (over-reveal)。
  - 失败时 obs 仍返回当前渲染图（state 没推进），task 的 `format_observation` 在文本中告知失败（PT/CR/AC 用前缀，SR 用 `_feedback`）。

## 4. 后续扩展（可选）

- [ ] `inverse_mc.py` —— 给 initial + final 反推 action（同样基于 `BaseTaskGraph`）
- [ ] `forward_freeform.py` —— 让 VLM 直接生成下一帧描述 / caption，绕开 MC
