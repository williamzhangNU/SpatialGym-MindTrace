"""MultiTurnOrchestrator — drives the observe -> act -> step loop."""

from __future__ import annotations
from time import sleep
from typing import TYPE_CHECKING

from .agents.vlm_agent import Conversation, Message, MessageContent
from .orchestrator_cfg import OrchestratorCfg

if TYPE_CHECKING:
    from .agents.vlm_agent import VLMAgent
    from .vlm_env import BaseVLMEnv


class MultiTurnOrchestrator:
    """Multi-turn VLM evaluation/training loop. Done envs receive null actions."""

    def __init__(self, cfg: OrchestratorCfg, vlm_env: BaseVLMEnv, agent: VLMAgent) -> None:
        self.cfg = cfg
        self.vlm_env = vlm_env
        self.agent = agent

    def run(self) -> dict:
        """Execute the multi-turn interaction loop.

        Returns:
            Dict with trajectories, metrics, and optionally rollout data.
        """
        # 1. Reset
        obs, info = self.vlm_env.reset()
        num_envs = self.vlm_env.num_envs
        system_prompt = self.vlm_env.get_system_prompt()

        # Init per-env conversations
        conversations: list[Conversation] = []
        for i in range(num_envs):
            user_content: list[MessageContent] = []
            for img in obs["image"][i]:
                user_content.append(MessageContent(type="image", image=img))
            user_content.append(MessageContent(type="text", text=obs["text"][i]))

            conv: Conversation = [
                Message(role="system", content=[MessageContent(type="text", text=system_prompt)]),
                Message(role="user", content=user_content),
            ]
            conversations.append(conv)

        active = [True] * num_envs
        trajectories: list[list[dict]] = [[] for _ in range(num_envs)]

        # 2. Multi-turn loop
        for turn in range(self.cfg.max_turns):
            sleep(1)  # avoid busy-looping if agent is fast or env is slow
            if not any(active):
                break

            # Only query agent for active envs (saves API costs)
            active_indices = [i for i in range(num_envs) if active[i]]
            active_conversations = [conversations[i] for i in active_indices]
            active_responses = self.agent.act(active_conversations) if active_conversations else []

            # Build full action list: null for inactive, agent response for active
            text_actions = [self.vlm_env.null_action] * num_envs
            for idx, response in zip(active_indices, active_responses):
                text_actions[idx] = response

            # Env step (batched — all envs stepped together)
            obs, rewards, terminated, truncated, info = self.vlm_env.step(text_actions)

            # Per-env update (only record active envs)
            for i in active_indices:
                conversations[i].append(
                    Message(role="assistant", content=[MessageContent(type="text", text=text_actions[i])])
                )

                trajectories[i].append({
                    "turn": turn,
                    "action": text_actions[i],
                    "reward": rewards[i].item(),
                    "terminated": terminated[i].item(),
                    "truncated": truncated[i].item(),
                })

                if terminated[i] or truncated[i]:
                    active[i] = False
                else:
                    user_content: list[MessageContent] = []
                    for img in obs["image"][i]:
                        user_content.append(MessageContent(type="image", image=img))
                    user_content.append(MessageContent(type="text", text=obs["text"][i]))
                    conversations[i].append(Message(role="user", content=user_content))

        # 3. Aggregate
        from .metrics import compute_epistemic_ratio, compute_sgs_score

        results = {
            "trajectories": trajectories,
            "sgs_score": compute_sgs_score(trajectories),
            "epistemic_ratio": compute_epistemic_ratio(trajectories),
        }

        if self.cfg.mode == "train":
            results["rollout_data"] = self._pack_grpo_rollout(conversations, trajectories)

        return results

    def _pack_grpo_rollout(self, conversations: list[Conversation], trajectories: list[list[dict]]) -> dict:
        """Pack conversation + reward data for GRPO training.

        Args:
            conversations: Per-env conversation histories.
            trajectories: Per-env trajectory records.

        Returns:
            Dict with conversations and rewards for GRPO.
        """
        # TODO: implement GRPO rollout packing
        return {"conversations": conversations, "trajectories": trajectories}
