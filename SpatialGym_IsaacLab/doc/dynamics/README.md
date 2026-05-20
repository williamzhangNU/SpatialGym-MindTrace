# Dynamics 模块（FD-MC）

> 设计 / 用法：[SpatialGym README — Forward Dynamics + Multiple Choice](../../../README.md#forward-dynamics--multiple-choice-fd-mc)。
> 调试 recipe：[`debugging-recipes.md`](debugging-recipes.md)，下文 "recipe #N" 均指该文件。
> State API 现状：MR / PT / SR / AC / CR 已迁移；NovelPathDiscovery 等 env 主体写完后再一次到位。详见 [`../state-api-refactor.md`](../state-api-refactor.md)。

## 1. 端到端验证（三条都跑通再开 §2）

- [ ] recipe #1（单步 smoke）：`avg_reward / success_rate` 是合法浮点数、`n_invalid_envs == 0`
- [ ] recipe #3（多步 path）：`path_length=3` 时 action 字符串恰含 2 个 `→`
- [ ] recipe #7（system prompt）：`Action vocabulary` / `Pick exactly one` / `<answer>` 三个标记都在

## 2. 接入新 task

> 步骤见上游 README "To opt a new task in"。每接入一个 task 跑 recipe #1 / #3 / #7 通过，再写 task 自己的边界测试。

每个新 task 要做的：

1. **`action_help`**：在 task graph 上设（参考 MR 的 `ACTION_HELP_TEMPLATE`，与 env 共享同一个常量）
2. **`parse_action`**：优先用 `core/utils/answer_tag.extract_answer_tag` 解析 `<answer>` tag，失败回落 task-specific regex（base 已自动注入 `<answer>` 说明）
3. **`sample_action`**：默认继承 `BaseTaskGraph`（委派给 `vlm_env.sample_random_action_with_tensor`），subclass 只需 `super().__init__(env)`。约定：
   - `sample_random_action` 不返回 `done` / terminator（episode 结束交给 `max_episode_steps`）
   - random 分布不要依赖 mid-episode 状态。若 reset 时 invariant（descriptions、num_targets）OK；若像 AC 的 reveal 会改 visibility，就 override `sample_action`
4. **`action_failed`**：含"非法动作"概念的 task 必须暴露（见 §3）
5. **gym register**：在 task 的 `__init__.py` 加一条 `SpatialGym-{Task}-FD-MC-v0`，`kwargs` 含 `task_graph_entry_point` / `fd_cfg_entry_point` / `vlm_cfg_entry_point`（参考 MR 的 `__init__.py`）

| Task | 状态 | 备注 |
|---|---|---|
| PerspectiveTaking | ✅ | `(az_idx, el_idx)`；out-of-range el → `action_failed` |
| ActiveClosure | ✅ | `(view, reveal_count)`；reveal 越界 → `action_failed`；FD 只 sample `reveal` |
| CameraRelocalization | ✅ | `(pos_ix, pos_iy, yaw_idx)`；blocked move → `action_failed` |
| SpatialRelation | ⏳ | env 重写中（action 词表待定）；见 [../pending-tasks.md §1](../pending-tasks.md#1-spatialrelation--env-重写-zhuangzhe) |
| NovelPathDiscovery | ⏳ | env 主体未实现，见 [../pending-tasks.md §2](../pending-tasks.md#2-novelpathdiscovery--实现-jingwen) |
| MentalFolding | ⏳ | design doc 未写；env / action 词表待定，见 [../pending-tasks.md §3](../pending-tasks.md#3-mental-folding--新-task-zhuangzhe) |

## 3. action_failed 约定（含"非法动作"概念的 task 必做）

> MR 不需要（rotation 总合法）；其他 task 一旦有"不可达 / 物理冲突"就必须暴露，否则 FD 会把失败也算成功。

- [x] **`info["action_failed"]: Tensor[bool]` per env**：`_pre_physics_step` 通过 `self._step_info["action_failed"]` 暴露上一步是否无效；状态不推进；不 `terminated` 也不 `truncated`。FD `_rollout_random_paths` 把它 OR 进 `ever_invalid` → `valid=False` → metric 剔除。
- 已暴露：PT / SR / CR / AC。
- 失败时 obs 仍渲染当前帧，task 的 `format_observation` 在文本里告知（PT/CR/AC 用前缀，SR 用 `_feedback`）。

## 4. 后续扩展（可选）

- [x] `inverse_mc.py` —— 给 initial + final 反推 action（已落地，见 [`inverse-mc-plan.md`](inverse-mc-plan.md)）
- [ ] `forward_freeform.py` —— 让 VLM 直接生成下一帧描述，绕开 MC

> 其余跨 FD/ID 的非 MVP 方向（prefix-shared distractor、action 分类采样等）见
> [`future-enhancements.md`](future-enhancements.md)。
