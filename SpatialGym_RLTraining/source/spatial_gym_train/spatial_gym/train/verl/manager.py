"""Driver-side multi-turn rollout manager. Design: docs/training/verl-design.md."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import ray
from omegaconf import DictConfig
from PIL import Image
from verl.experimental.agent_loop import AgentLoopManager, AgentLoopWorker, AsyncLLMServerManager
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.protocol import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import HFModelConfig
from verl.workers.rollout.replica import TokenOutput

from spatial_gym.protocol import (
    Conversation,
    append_assistant,
    append_user,
    init_conversation,
    make_turn_record,
)

from ..gym_adapter import SpatialGymVecEnv
from ..reward import TrainRewardCfg, compute_trajectory_reward
from ..rollout_collector import Rollout
from .logging_hook import Timer, WandbRolloutLogger
from .tokenization import tokenize_convo

__all__ = ["RolloutManager", "RolloutManagerContext"]


@dataclass
class RolloutManagerContext:
    """Deps that verl's fixed ``__init__`` can't accept. Set ``_ctx`` before ``TaskRunner().run()``."""

    vec_env: SpatialGymVecEnv
    train_reward_cfg: TrainRewardCfg
    max_turns: int
    wandb_logger: WandbRolloutLogger


# verl's AgentLoopManager.create() has a fixed 4-param __init__; extra deps
# must be injected out-of-band. Runner sets this before TaskRunner().run().
_ctx: RolloutManagerContext | None = None


@dataclass
class _RolloutTokens:
    """Per-rollout token scratchpad; layout mirrors ``AgentLoopOutput``."""

    prompt_ids: list[int] = field(default_factory=list)
    response_ids: list[int] = field(default_factory=list)
    response_mask: list[int] = field(default_factory=list)        # 1=asst, 0=user-obs (I3)
    response_logprobs: list[float] = field(default_factory=list)  # empty if vLLM returned None
    images: list[Image.Image] = field(default_factory=list)       # conversation order (I4)
    turns: list[dict] = field(default_factory=list)               # for compute_trajectory_reward

    def record_assistant(self, ids: list[int], logprobs: list[float] | None) -> None:
        self.response_ids.extend(ids)
        self.response_mask.extend([1] * len(ids))
        # logprobs is None when rollout.calculate_log_probs=False (verl default — actor recomputes).
        if logprobs is not None:
            self.response_logprobs.extend(logprobs)

    def record_user_obs(self, ids: list[int]) -> None:
        self.response_ids.extend(ids)
        self.response_mask.extend([0] * len(ids))
        # Skip if asst region didn't contribute logprobs — avoids creating a partial list.
        if self.response_logprobs:
            self.response_logprobs.extend([0.0] * len(ids))


class RolloutManager(AgentLoopManager):
    """Multi-turn rollout manager that drives ``SpatialGymVecEnv`` in lockstep.

    Overrides ``_init_agent_loop_workers`` to skip Ray worker actors (vec_env
    is a process-singleton) and ``generate_sequences`` for the K×B loop.
    Extra deps come from the module-level ``_ctx`` (see ``RolloutManagerContext``).
    """

    def __init__(
        self,
        config: DictConfig,
        worker_group: Any = None,
        rollout_resource_pool: Any = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            worker_group=worker_group,
            rollout_resource_pool=rollout_resource_pool,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )
        # Parent leaves these as raw DictConfig; materialize so .tokenizer /
        # .processor (model_config) and .top_p / .calculate_log_probs
        # (rollout_config) become attribute-accessible.
        self.model_config = omega_conf_to_dataclass(self.model_config, HFModelConfig)
        self.rollout_config = omega_conf_to_dataclass(self.rollout_config)

        assert _ctx is not None, "set manager._ctx before TaskRunner().run()"
        self.vec_env = _ctx.vec_env
        self.train_reward_cfg = _ctx.train_reward_cfg
        self.max_turns = _ctx.max_turns
        self.wandb_logger = _ctx.wandb_logger

        # Packer is stateless after construction (5 attrs are self.* pointers);
        # build once instead of per generate_sequences call.
        self._packer = self._build_packer()

        # vLLM gather + DataProto packing must run off the main thread:
        # Isaac Kit's update-tick handler calls asyncio's _check_running, which
        # raises if any event loop is running on the same thread. Keeping the
        # main thread loop-free lets Kit tick freely; async work is dispatched
        # to this daemon thread's long-lived loop via run_coroutine_threadsafe.
        self._async_loop = asyncio.new_event_loop()
        self._async_thread = threading.Thread(
            target=self._async_loop.run_forever, daemon=True, name="SpatialGymAsync",
        )
        self._async_thread.start()

    def _run_async(self, coros: list[Coroutine]) -> list:
        """Schedule ``coros`` concurrently on the daemon loop; block main thread until all complete."""
        async def _gather() -> list:
            return await asyncio.gather(*coros)
        return asyncio.run_coroutine_threadsafe(_gather(), self._async_loop).result()

    async def _init_agent_loop_workers(self) -> None:
        """Skip Ray worker actors; build a driver-side ``AsyncLLMServerManager`` (see class docstring)."""
        self.agent_loop_workers = []   # parent.generate_sequences chunks into these; we override it
        self.server_manager = AsyncLLMServerManager(
            self.config,
            list(zip(self.server_addresses, self.server_handles, strict=True)),
            load_balancer_handle=self.global_load_balancer,
        )

    # -- DataProto packing --

    def _to_agent_loop_output(self, tokens: _RolloutTokens) -> AgentLoopOutput:
        # multi_modal_data must be a dict (not None) — verl's _compute_multi_modal_inputs
        # calls .get("images") on it unconditionally.
        return AgentLoopOutput(
            prompt_ids=tokens.prompt_ids,
            response_ids=tokens.response_ids,
            response_mask=tokens.response_mask,
            response_logprobs=tokens.response_logprobs if tokens.response_logprobs else None,
            multi_modal_data={"images": tokens.images},
            reward_score=compute_trajectory_reward(tokens.turns, self.train_reward_cfg),
            num_turns=len(tokens.turns),
            metrics=AgentLoopMetrics(),
        )

    def _build_packer(self) -> AgentLoopWorker:
        # Stub an AgentLoopWorker to borrow _agent_loop_postprocess + _postprocess.
        # reward_loop_worker_handles=None is load-bearing: (1) makes _compute_score
        # a no-op, (2) enables the input_non_tensor_batch transparent-pass for uid.
        packer = AgentLoopWorker.__new__(AgentLoopWorker)
        packer.tokenizer = self.model_config.tokenizer
        packer.processor = self.model_config.processor
        packer.rollout_config = self.rollout_config
        packer.model_config = self.model_config
        packer.reward_loop_worker_handles = None
        return packer

    def _pack_dataproto(
        self,
        prompts: DataProto,
        outputs: list[AgentLoopOutput],
    ) -> DataProto:
        # input_non_tensor_batch auto-passes through uid — DO NOT reassign it afterwards.
        internal = self._run_async(
            [self._packer._agent_loop_postprocess(o, raw_prompt=None) for o in outputs]
        )
        return self._packer._postprocess(internal, input_non_tensor_batch=prompts.non_tensor_batch)

    # -- multi-turn rollout --

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """K×B multi-turn lockstep loop → batched ``DataProto``.

        Sync on purpose: main thread drives Isaac (reset / step) and dispatches
        vLLM gather + DataProto packing to the daemon loop via ``_run_async``.
        See ``__init__`` for the Isaac Kit / asyncio conflict this avoids.

        Invariants:

        * I1 — one ``vec_env.step()`` per turn (Isaac singleton requirement)
        * I2 — inactive envs skip vLLM; wrapper fills ``null_action``
        * I3 — ``response_mask[k]`` = 1 iff token k is assistant-generated
        * I4 — turn 0 carries the initial image set; non-terminal subsequent turns append 1 image
        * I5 — per-rollout ``request_id`` is sticky across turns for prefix caching
        """
        env = self.vec_env
        n = env.num_envs
        processor = self.model_config.processor
        tokenizer = self.model_config.tokenizer
        cfg = self.rollout_config
        sampling_params = dict(
            temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
            repetition_penalty=1.0, logprobs=cfg.calculate_log_probs,
        )

        timing: dict[str, float] = {}

        # Phase 1 — initial state: reset env, build turn-0 conversation, tokenize prompt.
        with Timer(timing, "env_reset"):
            obs, _info = env.reset()
        null_action = env.null_action
        conversations: list[Conversation] = [
            init_conversation(env.system_prompt, obs["text"][i], obs["image"][i])
            for i in range(n)
        ]
        bookkeeping: list[_RolloutTokens] = [_RolloutTokens() for _ in range(n)]
        request_ids: list[str] = [uuid4().hex for _ in range(n)]   # I5
        # last_prompt_ids[i] = full tokenization of conv[i] up to the current
        # generation prompt; reused as vLLM input AND as the prefix for the
        # next user-obs token delta (avoids a redundant retokenization).
        last_prompt_ids: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            ids, imgs = tokenize_convo(conversations[i], processor, add_generation_prompt=True)
            bookkeeping[i].prompt_ids = ids
            bookkeeping[i].images.extend(imgs)
            last_prompt_ids[i] = ids

        for turn in range(self.max_turns):
            active = [i for i in range(n) if env.active_mask[i]]
            if not active:
                break

            # Phase 2 — vLLM generation for active envs (cached prompt_ids; no retokenize).
            with Timer(timing, "vllm_gen"):
                gen_outputs: list[TokenOutput] = self._run_async([
                    self.server_manager.generate(
                        request_id=request_ids[i],
                        prompt_ids=last_prompt_ids[i],
                        sampling_params=sampling_params,
                        image_data=list(bookkeeping[i].images),
                    )
                    for i in active
                ])

            # Phase 3 — env step in lockstep (I1; inactive envs get null_action per I2).
            text_actions: list[str] = [null_action] * n
            for i, gen_out in zip(active, gen_outputs, strict=True):
                text_actions[i] = tokenizer.decode(gen_out.token_ids, skip_special_tokens=True)
            with Timer(timing, "env_step"):
                obs, rewards, terminated, truncated, info = env.step(text_actions)

            # Phase 4 — bookkeeping: record asst tokens (I3) + turn metrics;
            # for non-terminal turns, append user-obs and compute the token
            # delta against the cached prompt + asst (no extra retokenize).
            with Timer(timing, "tokenize"):
                for i, gen_out in zip(active, gen_outputs, strict=True):
                    asst_ids = list(gen_out.token_ids)
                    logprobs = list(gen_out.log_probs) if gen_out.log_probs is not None else None
                    append_assistant(conversations[i], text_actions[i])
                    bookkeeping[i].record_assistant(asst_ids, logprobs)
                    bookkeeping[i].turns.append(make_turn_record(
                        turn=turn,
                        raw_text=text_actions[i],
                        parsed_action=info["parsed_actions"][i],
                        reward=float(rewards[i].item()),
                        terminated=bool(terminated[i]),
                        truncated=bool(truncated[i]),
                        success=bool(_scalar(info["success"][i])),
                    ))

                    if bool(terminated[i]) or bool(truncated[i]):
                        continue
                    append_user(conversations[i], obs["text"][i], obs["image"][i])
                    next_prompt_ids, _ = tokenize_convo(
                        conversations[i], processor, add_generation_prompt=True
                    )
                    user_obs_ids = next_prompt_ids[len(last_prompt_ids[i]) + len(asst_ids):]
                    bookkeeping[i].record_user_obs(user_obs_ids)
                    last_prompt_ids[i] = next_prompt_ids
                    for img in obs["image"][i]:
                        bookkeeping[i].images.append(Image.fromarray(img))   # I4

        # Phase 5 — pack outputs + side-effects (wandb logging + DataProto for verl).
        with Timer(timing, "pack"):
            outputs = [self._to_agent_loop_output(bk) for bk in bookkeeping]
            self.wandb_logger(
                prompts,
                self._pack_rollouts(bookkeeping, outputs),
                [bk.images for bk in bookkeeping],
            )
            result = self._pack_dataproto(prompts, outputs)
        # verl compute_timing_metrics auto-pushes timing_s/{name} panels.
        result.meta_info["timing"] = timing
        return result

    def _pack_rollouts(
        self, bookkeeping: list[_RolloutTokens], outputs: list[AgentLoopOutput]
    ) -> list[Rollout]:
        """Bookkeeping → ``Rollout`` (same dataclass eval path emits)."""
        env = self.vec_env
        return [
            Rollout(
                env_idx=i,
                variation_id=env.variation_id(i),
                conversation=[],   # not consumed by logger path
                turns=bk.turns,
                reward=outputs[i].reward_score,
                success=bool(bk.turns[-1]["success"]) if bk.turns else False,
                turn_count=len(bk.turns),
            )
            for i, bk in enumerate(bookkeeping)
        ]


def _scalar(x: Any) -> Any:
    return x.item() if hasattr(x, "item") else x
