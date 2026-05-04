"""Forward Dynamics + Multiple-Choice (FD-MC) wrappers.

The two main classes — :class:`ForwardDynamicsMCEnv` (sim layer) and
:class:`VLMForwardDynamicsMCEnv` (VLM layer) — sit at the top of this file.
Cfg / metrics / helpers follow.

"MC" = multiple-choice. For other forms (free-form, inverse, multi-step) add a
sibling file (e.g. ``forward_freeform.py``, ``inverse_mc.py``).
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..metrics import BaseTaskMetrics, RunMetrics
from ..utils.seed import derive_seed
from ..vlm_env import IMAGE_PLACEHOLDER
from .base import (
    ActionEdge,
    BaseDynamicsEnv,
    BaseTaskGraph,
    DistractorSampler,
    DistractorSamplerCfg,
    MCQuery,
    RandomDistractorSampler,
    StateNode,
)

if TYPE_CHECKING:
    from ..base_env import BaseSpatialEnv


# ---------------------------------------------------------------------------
# Cfg
# ---------------------------------------------------------------------------


@dataclass
class ForwardDynamicsMCCfg:
    """Sim-layer FD-MC cfg. Independent of EnvCfg / VLMEnvCfg / AgentCfg."""

    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[DistractorSampler] = RandomDistractorSampler

    def task_settings(self) -> dict:
        """Returned to the orchestrator for run-metadata logging."""
        return {
            "form": "forward_mc",
            "num_distractors": self.sampler_cfg.num_distractors,
            "max_resamples": self.sampler_cfg.max_resamples,
            "sampler_cls": self.sampler_cls.__name__,
        }


@dataclass
class VLMForwardDynamicsMCEnvCfg:
    """VLM-layer FD-MC cfg."""

    system_prompt_template: str = (
        "You will see an INITIAL scene image, an ACTION description, and several "
        "CANDIDATE images labeled A, B, C, ... Pick the candidate that shows the "
        "scene AFTER the action is executed.\n"
        "Reply with exactly one capital letter (e.g. 'A')."
    )
    # All 26 letters by default; ``action_set`` slices to ``num_distractors + 1``.
    letters: tuple[str, ...] = tuple(string.ascii_uppercase)


# ---------------------------------------------------------------------------
# ForwardDynamicsMCEnv (sim layer)
# ---------------------------------------------------------------------------


class ForwardDynamicsMCEnv(BaseDynamicsEnv):
    """Sim-layer FD-MC wrapper. ``reset()`` → one :class:`MCQuery` per env.

    Composition over inheritance: wraps a ``BaseSpatialEnv`` and a
    ``BaseTaskGraph``. Renders ``D + 2`` batched passes — 1 initial scene,
    1 GT post-action (via ``env.step``), ``D`` distractors. ``D`` is the
    distractor count, distinct from the ``K`` in K×B env-parallelism.
    """

    def __init__(
        self,
        env: BaseSpatialEnv,
        task_graph: BaseTaskGraph,
        cfg: ForwardDynamicsMCCfg,
    ) -> None:
        self.env = env
        self.task_graph = task_graph
        self.cfg = cfg
        self.sampler: DistractorSampler = cfg.sampler_cls(cfg.sampler_cfg)
        self._rng = random.Random(derive_seed(env.cfg.seed, "forward_dynamics_mc"))
        self._queries: list[MCQuery] = []

    # -- Orchestrator-facing proxies (vlm_env.env.X calls reach here) --

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        spec = getattr(self.env, "spec", None)
        return spec.id if spec is not None and spec.id else self.env.__class__.__name__

    def create_metrics(self) -> ForwardDynamicsMCMetrics:
        return ForwardDynamicsMCMetrics()

    def episode_info(self) -> dict:
        if not self._queries:
            return {}
        return {
            "correct_index": [q.correct_index for q in self._queries],
            "action_name": [q.action.name for q in self._queries],
            "num_choices": [len(q.candidate_images) for q in self._queries],
        }

    # -- Episode construction --

    def reset(self) -> list[MCQuery]:
        """Build one MCQuery per env via the FD-MC pipeline.

        Pipeline (each step is a small helper below):

            1. ``_sample_episode``           — pick s_init + ActionEdge per env
            2. ``_render_all(s_inits)``      — initial scene (1 render pass)
            3. ``_apply_actions``            — env.step → GT next state + image (1 pass)
            4. ``_sample_distractors``       — D distinct distractors per env
            5. ``_render_distractor_slots``  — D passes (one per slot, all envs)
            6. ``_build_query`` × N envs     — shuffle [gt, *distractors] per env

        Total render passes: ``D + 2`` (D = num_distractors, distinct from
        K in K×B env-parallelism); wall time scales with D, not N.
        """
        self.env.reset()
        edges = self.task_graph.edges()
        if not edges:
            raise RuntimeError("BaseTaskGraph.edges() returned empty list.")

        s_inits, actions = self._sample_episode(edges)
        initial_imgs = self._render_all(s_inits)
        gt_states, gt_imgs = self._apply_actions(actions)
        distractors = self._sample_distractors(s_inits, gt_states)
        distractor_imgs = self._render_distractor_slots(distractors)

        self._queries = [
            self._build_query(i, initial_imgs[i], actions[i], gt_states[i],
                              gt_imgs[i], distractors[i], distractor_imgs)
            for i in range(self.num_envs)
        ]
        return self._queries

    # -- Pipeline helpers (each is one stage of reset; ordered to match the
    # pipeline above for top-down readability) --

    def _sample_episode(
        self, edges: list[ActionEdge],
    ) -> tuple[list[StateNode], list[ActionEdge]]:
        """Stage 1: per env, sample one starting state and one action edge.

        Returns:
            ``(s_inits, actions)`` — both lists of length ``num_envs``.
        """
        s_inits = [self.task_graph.sample_state(i, self._rng) for i in range(self.num_envs)]
        actions = [self._rng.choice(edges) for _ in range(self.num_envs)]
        return s_inits, actions

    def _render_all(self, states: list[StateNode]) -> np.ndarray:
        """Generic render helper (stages 2 + 5): set buffer → flush → render → capture.

        For all envs in parallel: write each env's target state to the task
        graph's buffer, flush to sim with a single ``commit_to_sim`` call,
        render once.

        Returns:
            ``(N, H, W, 3)`` uint8 image batch.
        """
        for i, s in enumerate(states):
            self.task_graph.set_state(i, s)
        self.task_graph.commit_to_sim(list(range(self.num_envs)))
        self.env._sync_and_render()
        return self._capture_images()

    def _apply_actions(
        self, actions: list[ActionEdge],
    ) -> tuple[list[StateNode], np.ndarray]:
        """Stage 3: step the underlying env once with per-env action tensors.

        ``env.step`` applies the action and triggers its own render pass, so we
        capture the GT post-action image without an extra render.

        Returns:
            ``(gt_states, gt_imgs)`` — list of GT next-states and ``(N, H, W, 3)`` image batch.
        """
        action_tensor = torch.tensor(
            [list(a.tensor) for a in actions],
            device=self.env.device, dtype=torch.float32,
        )
        self.env.step(action_tensor)
        gt_states = [self.task_graph.get_state(i) for i in range(self.num_envs)]
        return gt_states, self._capture_images()

    def _sample_distractors(
        self, s_inits: list[StateNode], gt_states: list[StateNode],
    ) -> list[list[StateNode]]:
        """Stage 4: per env, sample D distractors distinct from ``s_init`` and ``gt``.

        Returns:
            Outer list length ``num_envs``; inner length ``num_distractors``.
        """
        return [
            self.sampler.sample(self.task_graph, i, s_inits[i], gt_states[i], self._rng)
            for i in range(self.num_envs)
        ]

    def _render_distractor_slots(
        self, distractors: list[list[StateNode]],
    ) -> list[np.ndarray]:
        """Stage 5: render one slot at a time (D total passes, batched across envs).

        For slot ``d``: every env's d-th distractor is set together, then a
        single render captures all N envs at once. This is the D×N → D speedup
        described in the design doc.

        Returns:
            List of length ``D``; each element ``(N, H, W, 3)`` uint8.
        """
        D = self.cfg.sampler_cfg.num_distractors
        return [self._render_all([distractors[i][d] for i in range(self.num_envs)]) for d in range(D)]

    def _build_query(
        self,
        env_idx: int,
        initial_img: np.ndarray,
        action: ActionEdge,
        gt_state: StateNode,
        gt_img: np.ndarray,
        distractors: list[StateNode],
        distractor_imgs: list[np.ndarray],
    ) -> MCQuery:
        """Stage 6: per env, shuffle ``[gt, *distractors]`` and assemble one query.

        GT lives at index 0 pre-shuffle; ``correct_index`` is its post-shuffle
        position so the VLM layer can score answers without re-deriving it.
        """
        states = [gt_state, *distractors]                                # idx 0 = GT pre-shuffle
        imgs = [gt_img, *(d_imgs[env_idx] for d_imgs in distractor_imgs)]
        order = list(range(len(states)))
        self._rng.shuffle(order)
        return MCQuery(
            initial_image=initial_img,
            action=action,
            candidate_images=[imgs[j] for j in order],
            candidate_states=[states[j] for j in order],
            correct_index=order.index(0),
        )

    def _capture_images(self) -> np.ndarray:
        """Read the most recent render's scene-camera RGB as ``(N, H, W, 3)`` uint8.

        Should be called immediately after ``BaseSpatialEnv._sync_and_render``
        (or ``env.step``) — the camera buffer is overwritten by the next render.
        """
        rgb = self.env.scene["camera"].data.output["rgb"][..., :3]
        if rgb.is_floating_point():
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8)
        return rgb.cpu().numpy()


# ---------------------------------------------------------------------------
# VLMForwardDynamicsMCEnv (VLM layer)
# ---------------------------------------------------------------------------


# Match a single capital letter as a standalone token.
_LETTER_RE: re.Pattern = re.compile(r"\b([A-Z])\b")


class VLMForwardDynamicsMCEnv:
    """VLM-layer FD-MC wrapper. Single-turn MCQ over MCQuery instances.

    Composition over inheritance: implements the orchestrator-facing interface
    (``num_envs / null_action / action_set / task_name / get_system_prompt /
    reset / step``) without subclassing :class:`BaseVLMEnv`, since FD-MC has no
    underlying ``env.step`` flow.
    """

    def __init__(
        self,
        dyn_env: ForwardDynamicsMCEnv,
        cfg: VLMForwardDynamicsMCEnvCfg,
    ) -> None:
        self.env = dyn_env
        self.cfg = cfg
        self._queries: list[MCQuery] = []
        self._rng = random.Random(
            derive_seed(dyn_env.env.cfg.seed, "sample_random_action")
        )
        self._validate_letters()

    def _validate_letters(self) -> None:
        n_choices = self.env.cfg.sampler_cfg.num_distractors + 1
        if len(self.cfg.letters) < n_choices:
            raise ValueError(
                f"VLMForwardDynamicsMCEnvCfg.letters has {len(self.cfg.letters)} entries "
                f"but {n_choices} are needed (1 GT + {n_choices - 1} distractors)."
            )

    # -- Orchestrator interface --

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        return self.env.task_name

    @property
    def null_action(self) -> str:
        return ""  # single-turn — never sent to step()

    @property
    def action_set(self) -> list[str]:
        n = self.env.cfg.sampler_cfg.num_distractors + 1
        return list(self.cfg.letters[:n])

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        """Random letter from ``action_set`` (used by ``RandomProxyAgent``)."""
        return self._rng.choice(self.action_set)

    def reset(self) -> tuple[dict, dict]:
        """Build queries via the FD env, format as VLM observations."""
        queries = self.env.reset()
        self._queries = queries
        letters = self.action_set
        return (
            {
                "image": [[q.initial_image, *q.candidate_images] for q in queries],
                "text": [_format_query(q, letters) for q in queries],
            },
            {
                "correct_index": [q.correct_index for q in queries],
                "action_name": [q.action.name for q in queries],
            },
        )

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Score letter choices. Single-turn: always terminates."""
        n = self.num_envs
        letters = self.action_set
        device = self.env.env.device

        parsed: list[str] = []
        success_list: list[bool] = []
        for i, text in enumerate(text_actions):
            choice = _parse_letter(text, letters)
            parsed.append(choice if choice is not None else self.null_action)
            success_list.append(
                choice is not None and letters.index(choice) == self._queries[i].correct_index
            )

        rewards = torch.tensor([1.0 if s else 0.0 for s in success_list], device=device)
        terminated = torch.ones(n, dtype=torch.bool, device=device)
        truncated = torch.zeros(n, dtype=torch.bool, device=device)
        info = {
            "parsed_actions": parsed,
            "success": torch.tensor(success_list, dtype=torch.bool, device=device),
        }
        # Post-end obs: empty (orchestrator won't append a follow-up user turn).
        obs = {"image": [[] for _ in range(n)], "text": ["" for _ in range(n)]}
        return obs, rewards, terminated, truncated, info


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class ForwardDynamicsMCMetrics(BaseTaskMetrics):
    """Adds per-action accuracy on top of the base success_rate / avg_reward."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        run = super().compute(trajectories, task_settings, episode_info)
        action_names = (episode_info or {}).get("action_name", []) if episode_info else []

        per_action: dict[str, list[int]] = {}     # name -> [n_correct, n_total]
        per_env_rows: list[dict] = []
        for i, traj in enumerate(trajectories):
            if not traj:
                continue
            success = bool(traj[-1].get("success", False))
            name = action_names[i] if i < len(action_names) else "unknown"
            counts = per_action.setdefault(name, [0, 0])
            counts[0] += int(success)
            counts[1] += 1
            per_env_rows.append({
                "env_idx": i,
                "action": name,
                "success": success,
                "raw_text": traj[-1].get("raw_text", ""),
                "parsed_action": traj[-1].get("parsed_action", ""),
            })

        run.per_env = per_env_rows
        for name, (correct, total) in per_action.items():
            run.scalars[f"acc_{name}"] = correct / total if total else 0.0
        return run


# ---------------------------------------------------------------------------
# Module-private helpers
# ---------------------------------------------------------------------------


def _parse_letter(text: str, letters: list[str]) -> str | None:
    """Return the first valid single-letter token in ``text``, else ``None``."""
    if not text:
        return None
    for m in _LETTER_RE.finditer(text):
        if m.group(1) in letters:
            return m.group(1)
    return None


def _format_query(q: MCQuery, letters: list[str]) -> str:
    """Build user-turn text with one ``<IMAGE>`` placeholder per slot."""
    parts = [
        f"INITIAL scene: {IMAGE_PLACEHOLDER}",
        f"ACTION: {q.action.name}",
        "Which CANDIDATE shows the scene AFTER the action?",
    ]
    parts.extend(f"{letters[i]}: {IMAGE_PLACEHOLDER}" for i in range(len(q.candidate_images)))
    parts.append("Reply with exactly one letter.")
    return " ".join(parts)
