"""``SpatialGymAgentLoopManager`` — driver-side multi-turn rollout manager.

Design: docs/training/verl-design.md.
"""

from __future__ import annotations

import asyncio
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
from verl.utils.ray_utils import auto_await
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
from .logging_hook import WandbRolloutLogger
from .tokenization import tokenize_convo, tokenize_last_user

__all__ = ["SpatialGymAgentLoopManager"]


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


class SpatialGymAgentLoopManager(AgentLoopManager):
    """``AgentLoopManager`` subclass that drives ``SpatialGymVecEnv`` in lockstep.

    Lifecycle: parent's ``create()`` calls ``_initialize_llm_servers`` →
    ``_init_global_load_balancer`` → ``_init_agent_loop_workers`` via instance
    dispatch. We override only the last step — vec_env is a process-singleton,
    so we skip Ray worker actors and drive the K×B loop from the driver via
    one ``AsyncLLMServerManager``.

    Injection: ``vec_env`` / ``train_reward_cfg`` / ``max_turns`` ride on the
    class-level ``_INJECT`` dict — the 4-kw ``__init__`` signature is fixed by
    verl and has no slot for them. Set ``_INJECT`` before ``run_ppo()``.
    """

    _INJECT: dict[str, Any] = {}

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

        if not self._INJECT:
            raise RuntimeError("SpatialGymAgentLoopManager._INJECT is empty — set it before run_ppo().")
        self.vec_env: SpatialGymVecEnv = self._INJECT["vec_env"]
        self.train_reward_cfg: TrainRewardCfg = self._INJECT["train_reward_cfg"]
        self.max_turns: int = self._INJECT["max_turns"]
        self.wandb_logger: WandbRolloutLogger = self._INJECT["wandb_logger"]

        # Packer is stateless after construction (5 attrs are self.* pointers);
        # build once instead of per generate_sequences call.
        self._packer = self._build_packer()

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

    async def _pack_dataproto(
        self,
        prompts: DataProto,
        outputs: list[AgentLoopOutput],
    ) -> DataProto:
        # input_non_tensor_batch auto-passes through uid — DO NOT reassign it afterwards.
        internal = await asyncio.gather(
            *[self._packer._agent_loop_postprocess(o, raw_prompt=None) for o in outputs]
        )
        return self._packer._postprocess(list(internal), input_non_tensor_batch=prompts.non_tensor_batch)

    # -- multi-turn rollout --

    @auto_await
    async def generate_sequences(self, prompts: DataProto) -> DataProto:
        """K×B multi-turn lockstep loop → batched ``DataProto``.

        Invariants:

        * I1 — one ``vec_env.step()`` per turn (Isaac singleton requirement)
        * I2 — inactive envs skip vLLM; wrapper fills ``null_action``
        * I3 — ``response_mask[k]`` = 1 iff token k is assistant-generated
        * I4 — turn 0 carries the initial image set; non-terminal subsequent turns append 1 image
        * I5 — per-rollout ``request_id`` is sticky across turns for prefix caching
        """
        env = self.vec_env
        n = env.num_envs
        # processor for VLMs, tokenizer for text-only.
        chat_target: Any = self.model_config.processor or self.model_config.tokenizer
        cfg = self.rollout_config
        sampling_params = dict(
            temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
            repetition_penalty=1.0, logprobs=cfg.calculate_log_probs,
        )

        obs, _info = env.reset()
        null_action = env.null_action

        conversations: list[Conversation] = [
            init_conversation(env.system_prompt, obs["text"][i], obs["image"][i])
            for i in range(n)
        ]
        bookkeeping: list[_RolloutTokens] = [_RolloutTokens() for _ in range(n)]
        request_ids: list[str] = [uuid4().hex for _ in range(n)]   # I5

        for i in range(n):
            ids, imgs = tokenize_convo(conversations[i], chat_target, add_generation_prompt=True)
            bookkeeping[i].prompt_ids = ids
            bookkeeping[i].images.extend(imgs)

        for turn in range(self.max_turns):
            active = [i for i in range(n) if env.active_mask[i]]
            if not active:
                break

            if turn == 0:
                prompts_for_vllm: list[tuple[list[int], list[Image.Image]]] = [
                    (bookkeeping[i].prompt_ids, list(bookkeeping[i].images)) for i in active
                ]
            else:
                prompts_for_vllm = [
                    tokenize_convo(conversations[i], chat_target, add_generation_prompt=True)
                    for i in active
                ]

            gen_outputs: list[TokenOutput] = await asyncio.gather(*[
                self.server_manager.generate(
                    request_id=request_ids[i],
                    prompt_ids=p_ids,
                    sampling_params=sampling_params,
                    image_data=imgs,
                )
                for i, (p_ids, imgs) in zip(active, prompts_for_vllm, strict=True)
            ])

            tokenizer = self.model_config.tokenizer
            text_actions: list[str] = [null_action] * n   # I2
            for i, gen_out in zip(active, gen_outputs, strict=True):
                text_actions[i] = tokenizer.decode(gen_out.token_ids, skip_special_tokens=True)

            obs, rewards, terminated, truncated, info = env.step(text_actions)   # I1
            parsed = info["parsed_actions"]
            success = info["success"]

            for i, gen_out in zip(active, gen_outputs, strict=True):
                ids = list(gen_out.token_ids)
                logprobs = list(gen_out.log_probs) if gen_out.log_probs is not None else None
                append_assistant(conversations[i], text_actions[i])
                bookkeeping[i].record_assistant(ids, logprobs)   # I3

                bookkeeping[i].turns.append(make_turn_record(
                    turn=turn,
                    raw_text=text_actions[i],
                    parsed_action=parsed[i],
                    reward=float(rewards[i].item()),
                    terminated=bool(terminated[i]),
                    truncated=bool(truncated[i]),
                    success=bool(_scalar(success[i])),
                ))

                if not (bool(terminated[i]) or bool(truncated[i])):
                    append_user(conversations[i], obs["text"][i], obs["image"][i])
                    user_ids = tokenize_last_user(conversations[i], chat_target)
                    bookkeeping[i].record_user_obs(user_ids)
                    for img in obs["image"][i]:
                        bookkeeping[i].images.append(Image.fromarray(img))   # I4

        outputs = [self._to_agent_loop_output(bk) for bk in bookkeeping]
        # Manager owns invocation only; gating + table construction live in logging_hook + wandb_logging.
        self.wandb_logger(
            prompts,
            self._pack_rollouts(bookkeeping, outputs),
            [bk.images for bk in bookkeeping],
        )
        return await self._pack_dataproto(prompts, outputs)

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
