"""MultiTurnOrchestrator — drives the observe -> act -> step loop."""

from __future__ import annotations

import dataclasses
import time
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from .agents.vlm_agent import Conversation, Message, MessageContent
from .metrics import TurnRecord
from .orchestrator_cfg import OrchestratorCfg
from .trajectory_logging import save_run
from .vlm_env import IMAGE_PLACEHOLDER

if TYPE_CHECKING:
    from .agents.vlm_agent import VLMAgent
    from .vlm_env import BaseVLMEnv


def _build_user_content(text: str, images: list[np.ndarray]) -> list[MessageContent]:
    """Split text on ``<IMAGE>`` placeholders and interleave with images.

    If text contains no placeholders, all images are prepended before the text.
    """
    num_placeholders = text.count(IMAGE_PLACEHOLDER)
    if num_placeholders == 0:
        # produces "<IMAGE>...<IMAGE>" + text — same as appending images first.
        text = IMAGE_PLACEHOLDER * len(images) + text
        num_placeholders = len(images)

    assert num_placeholders == len(images), (
        f"Expected {num_placeholders} images for {num_placeholders} placeholders, got {len(images)}"
    )
    content: list[MessageContent] = []
    for i, part in enumerate(text.split(IMAGE_PLACEHOLDER)):
        if part.strip():
            content.append(MessageContent(type="text", text=part.strip()))
        if i < num_placeholders:
            content.append(MessageContent(type="image", image=images[i]))
    return content


class MultiTurnOrchestrator:
    """Multi-turn VLM evaluation loop. Done envs receive null actions."""

    def __init__(self, cfg: OrchestratorCfg, vlm_env: BaseVLMEnv, agent: VLMAgent) -> None:
        self.cfg = cfg
        self.vlm_env = vlm_env
        self.agent = agent
        self._metrics = vlm_env.env.create_metrics()

    def run(self) -> dict:
        """Execute the multi-turn interaction loop.

        Returns:
            Dict with trajectories, metrics, and optionally rollout data.
        """
        # 1. Reset
        # Record start time for metadata
        started_at = datetime.now()
        wall_start = time.monotonic()

        obs, info = self.vlm_env.reset()
        num_envs = self.vlm_env.num_envs
        system_prompt = self.vlm_env.get_system_prompt()
        task_settings = self.vlm_env.env.cfg.task_settings()
        # Unwrap dyn wrappers (BaseDynamicsEnv exposes inner BaseSpatialEnv as .env).
        base_env = getattr(self.vlm_env.env, "env", self.vlm_env.env)
        env_settings = base_env.cfg.env_settings()
        episode_info = self.vlm_env.env.episode_info()

        # Init per-env conversations
        conversations: list[Conversation] = []
        for i in range(num_envs):
            conv: Conversation = [
                Message(role="system", content=[MessageContent(type="text", text=system_prompt)]),
                Message(role="user", content=_build_user_content(obs["text"][i], obs["image"][i])),
            ]
            conversations.append(conv)

        # Per-env validity mask from reset; tasks that omit "valid" default to all-active.
        active = list(info.get("valid", [True] * num_envs))
        trajectories: list[list[dict]] = [[] for _ in range(num_envs)]

        # 2. Multi-turn loop
        for turn in tqdm(range(self.cfg.max_turns), desc="Turns", unit="turn"):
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
            parsed_actions = info.get("parsed_actions", text_actions)
            success_flags = info.get("success", terminated)
            extras = info.get("extras", {})  # tasks opt in via _step_info["extras"]

            # Update conversations, trajectories, and active status
            for i in active_indices:
                conversations[i].append(
                    Message(role="assistant", content=[MessageContent(type="text", text=text_actions[i])])
                )

                turn_dict = dataclasses.asdict(TurnRecord(
                    turn=turn,
                    raw_text=text_actions[i],
                    parsed_action=parsed_actions[i],
                    reward=rewards[i].item(),
                    terminated=terminated[i].item(),
                    truncated=truncated[i].item(),
                    success=success_flags[i].item(),
                ))
                # Namespace extras to avoid colliding with TurnRecord fields.
                if extras:
                    turn_dict["extras"] = {k: v[i].item() for k, v in extras.items()}
                trajectories[i].append(turn_dict)

                if terminated[i] or truncated[i]:
                    active[i] = False
                else:
                    content = _build_user_content(obs["text"][i], obs["image"][i])
                    conversations[i].append(Message(role="user", content=content))

        # 3. Aggregate
        finished_at = datetime.now()
        wall_time_s = time.monotonic() - wall_start
        num_turns = max(len(t) for t in trajectories) if trajectories else 0
        run_metrics = self._metrics.compute(trajectories, task_settings, episode_info)
        results: dict = {"trajectories": trajectories, **run_metrics.scalars}

        print(f"[INFO] Orchestrator finished: {num_turns} turns, {num_envs} envs, {wall_time_s:.2f}s total")

        # 4. Save trajectories
        if self.cfg.save_trajectories:
            metadata = {
                "task": self.vlm_env.task_name,
                "agent_cfg": dataclasses.asdict(self.agent.cfg),
                "agent_class": self.agent.__class__.__name__,
                "env_settings": env_settings,
                "task_settings": task_settings,
                "episode_info": episode_info,
                "max_turns": self.cfg.max_turns,
                "num_envs": num_envs,
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "wall_time_s": round(wall_time_s, 1),
            }
            run_dir = save_run(
                log_dir=self.cfg.log_dir,
                task_name=self.vlm_env.task_name,
                agent_model=self.agent.cfg.model,
                trajectories=trajectories,
                conversations=conversations,
                metadata=metadata,
                metrics=run_metrics,
                log_image_envs=self.cfg.log_image_envs,
            )
            results["run_dir"] = str(run_dir)

        return results
