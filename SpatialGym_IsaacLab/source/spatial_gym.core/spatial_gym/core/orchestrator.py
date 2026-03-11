"""MultiTurnOrchestrator — drives the observe → act → step loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .agents.vlm_agent import Conversation, Message, MessageContent
from .orchestrator_cfg import OrchestratorCfg

if TYPE_CHECKING:
    from .agents.vlm_agent import VLMAgent
    from .wrapper import BaseVLMEnvWrapper


class MultiTurnOrchestrator:
    """Runs multi-turn VLM evaluation or training rollouts.

    Maintains per-env conversation history and delegates decisions to the agent.
    """

    def __init__(self, cfg: OrchestratorCfg, env_wrapper: BaseVLMEnvWrapper, agent: VLMAgent) -> None:
        self.cfg = cfg
        self.env_wrapper = env_wrapper
        self.agent = agent

    def run(self) -> dict:
        """Execute the multi-turn interaction loop.

        Returns:
            Dict with trajectories, metrics, and optionally rollout data for training.
        """
        # 1. Reset
        images, prompts, info = self.env_wrapper.reset()
        num_envs = self.env_wrapper.num_envs
        system_prompt = self.env_wrapper.get_system_prompt()

        # Init per-env conversations
        conversations: list[Conversation] = []
        for i in range(num_envs):
            conv: Conversation = [
                Message(role="system", content=[MessageContent(type="text", text=system_prompt)]),
                Message(role="user", content=[
                    MessageContent(type="image", image=images[i]),
                    MessageContent(type="text", text=prompts[i]),
                ]),
            ]
            conversations.append(conv)

        active = [True] * num_envs
        trajectories: list[list[dict]] = [[] for _ in range(num_envs)]

        # 2. Multi-turn loop
        for turn in range(self.cfg.max_turns):
            if not any(active):
                break

            # Agent decides
            text_actions = self.agent.act(conversations)

            # Env step
            images, rewards, terminated, truncated, info = self.env_wrapper.step(text_actions)

            # Per-env update
            for i in range(num_envs):
                if not active[i]:
                    continue

                # Append assistant response
                conversations[i].append(
                    Message(role="assistant", content=[MessageContent(type="text", text=text_actions[i])])
                )

                # Record trajectory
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
                    # Append next observation
                    obs_text = self.env_wrapper.format_observation(i, info)
                    conversations[i].append(
                        Message(role="user", content=[
                            MessageContent(type="image", image=images[i]),
                            MessageContent(type="text", text=obs_text),
                        ])
                    )

        # 3. Aggregate
        from .metrics import compute_sgs_score, compute_epistemic_ratio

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
