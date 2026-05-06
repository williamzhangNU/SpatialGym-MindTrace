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
from ..utils.answer_tag import extract_answer_tag
from ..utils.seed import derive_seed
from ..vlm_env import IMAGE_PLACEHOLDER, BaseVLMEnv
from .base import (
    ActionEdge,
    ActionPath,
    BaseDynamicsEnv,
    BaseTaskGraph,
    DistractorSampler,
    DistractorSamplerCfg,
    MCQuestion,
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
    """Sim-layer FD-MC cfg. Independent of EnvCfg / VLMEnvCfg / AgentCfg.

    ``path_length_range`` is ``(min, max)`` inclusive; each env samples its
    own length uniformly. Default ``(1, 1)`` reproduces single-step MCQ.
    """

    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[DistractorSampler] = RandomDistractorSampler
    path_length_range: tuple[int, int] = (1, 1)

    def task_settings(self) -> dict:
        """Returned to the orchestrator for run-metadata logging."""
        return {
            "form": "forward_mc",
            "num_distractors": self.sampler_cfg.num_distractors,
            "max_resamples": self.sampler_cfg.max_resamples,
            "sampler_cls": self.sampler_cls.__name__,
            "path_length_range": list(self.path_length_range),
        }


@dataclass
class VLMForwardDynamicsMCEnvCfg:
    """VLM-layer FD-MC cfg.

    Template placeholders ``{letters}``, ``{n_choices}``, ``{action_help}`` are
    filled at runtime by :meth:`VLMForwardDynamicsMCEnv.get_system_prompt`; the
    ``<answer>`` instruction is appended by the base.
    """

    system_prompt_template: str = (
        "You are answering a forward-dynamics multiple-choice question about a "
        "3D scene.\n\n"
        "You will see:\n"
        "  - one INITIAL scene image,\n"
        "  - an ACTION (or a sequence of actions joined by '→') applied to it,\n"
        "  - {n_choices} CANDIDATE images labeled {letters}.\n\n"
        "Exactly one candidate shows the scene AFTER the action(s) are executed; "
        "the others are distractors. Pick exactly one of {letters}. You may "
        "briefly think step by step before answering.\n\n"
        "{action_help}"
    )
    # All 26 letters by default; ``action_set`` slices to ``num_distractors + 1``.
    letters: tuple[str, ...] = tuple(string.ascii_uppercase)


# ---------------------------------------------------------------------------
# ForwardDynamicsMCEnv (sim layer)
# ---------------------------------------------------------------------------


class ForwardDynamicsMCEnv(BaseDynamicsEnv):
    """Sim-layer FD-MC wrapper — composes a ``BaseSpatialEnv`` + ``BaseTaskGraph``; ``reset() → list[MCQuestion]``."""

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
        # Keyed by variation_id so the B repeats of one variation share a seed (K×B replay).
        self._rngs: list[random.Random] = [
            random.Random(derive_seed(env.cfg.seed, "forward_dynamics_mc", env.variation_ids[i].item()))
            for i in range(env.num_envs)
        ]
        self._questions: list[MCQuestion] = []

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
        if not self._questions:
            return {}
        return {
            "correct_index": [q.correct_index for q in self._questions],
            "action_name": [q.action.name for q in self._questions],
            "num_choices": [len(q.candidate_images) for q in self._questions],
            "valid": [q.valid for q in self._questions],
        }

    # -- Episode construction --

    def reset(self) -> list[MCQuestion]:
        """Build one MCQuestion per env. ``D + 2`` render passes regardless of path length (multi-step ``env.step`` captures only at the end)."""
        lo, hi = self.cfg.path_length_range
        assert 1 <= lo <= hi, f"path_length_range must satisfy 1 <= min <= max, got {self.cfg.path_length_range}"

        self.env.reset()
        s_inits = [self.task_graph.sample_state(i, self._rngs[i]) for i in range(self.num_envs)]
        initial_imgs = self._render_states(s_inits)
        paths, gt_states, gt_imgs, valid = self._rollout_random_paths()
        distractors = self._sample_distractors(s_inits, gt_states)
        distractor_imgs = self._render_distractor_slots(distractors)

        self._questions = [
            self._build_question(
                i, initial_imgs[i], paths[i], gt_states[i],
                gt_imgs[i], distractors[i], distractor_imgs, valid[i],
            )
            for i in range(self.num_envs)
        ]
        return self._questions

    # -- Pipeline helpers --

    def _render_states(self, states: list[StateNode]) -> np.ndarray:
        """Set per-env states, flush once, render once, capture batched RGB."""
        self.env.set_states(states)
        self.env.commit_states()
        self.env._sync_and_render()
        return self._capture_images()

    def _rollout_random_paths(
        self,
    ) -> tuple[list[ActionPath], list[StateNode], np.ndarray, list[bool]]:
        """Sample + step a random ``ActionPath`` per env on the real env. ``valid=False`` on terminate / truncate / ``info["action_failed"]``."""
        candidate_edges = self.task_graph.edges
        assert candidate_edges, "BaseTaskGraph.edges is empty."

        device = self.env.device
        n = self.num_envs
        lo, hi = self.cfg.path_length_range

        # Pre-draw per env so each RNG advances exactly ``1 + length_i`` times.
        lengths = [self._rngs[i].randint(lo, hi) for i in range(n)]
        edge_seqs: list[list[int]] = [
            [self._rngs[i].randrange(len(candidate_edges)) for _ in range(lengths[i])]
            for i in range(n)
        ]
        lengths_t = torch.tensor(lengths, device=device, dtype=torch.long)
        max_len = int(lengths_t.max().item())
        action_dim = len(candidate_edges[0].tensor)
        edge_table = torch.tensor(
            [list(e.tensor) for e in candidate_edges], device=device, dtype=torch.float32,
        )  # (E, action_dim)

        chosen_edges: list[list[ActionEdge]] = [[] for _ in range(n)]
        ever_invalid = torch.zeros(n, dtype=torch.bool, device=device)

        for step_idx in range(max_len):
            active = (~ever_invalid) & (step_idx < lengths_t)
            edge_idx = torch.tensor(
                [edge_seqs[i][step_idx] if step_idx < lengths[i] else 0 for i in range(n)],
                device=device, dtype=torch.long,
            )
            action_tensor = torch.zeros(n, action_dim, device=device)
            action_tensor[active] = edge_table[edge_idx[active]]

            for i, do_step in enumerate(active.tolist()):
                if do_step:
                    chosen_edges[i].append(candidate_edges[edge_seqs[i][step_idx]])

            _, _, terminated, truncated, info = self.env.step(action_tensor)
            ever_invalid |= terminated | truncated
            ever_invalid |= info.get("action_failed", torch.zeros_like(terminated))

        valid = (~ever_invalid).tolist()
        paths = [ActionPath(edges=tuple(c)) for c in chosen_edges]
        return paths, self.env.get_states(), self._capture_images(), valid

    def _sample_distractors(
        self, s_inits: list[StateNode], gt_states: list[StateNode],
    ) -> list[list[StateNode]]:
        """Per env, sample ``D`` distractors distinct from ``s_init`` and ``gt``."""
        return [
            self.sampler.sample(self.task_graph, i, s_inits[i], gt_states[i], self._rngs[i])
            for i in range(self.num_envs)
        ]

    def _render_distractor_slots(
        self, distractors: list[list[StateNode]],
    ) -> list[np.ndarray]:
        """Render slot-by-slot batched over envs (``D`` total passes, not ``D×N``)."""
        D = self.cfg.sampler_cfg.num_distractors
        return [self._render_states([distractors[i][d] for i in range(self.num_envs)]) for d in range(D)]

    def _build_question(
        self,
        env_idx: int,
        initial_img: np.ndarray,
        action: ActionPath,
        gt_state: StateNode,
        gt_img: np.ndarray,
        distractors: list[StateNode],
        distractor_imgs: list[np.ndarray],
        valid: bool,
    ) -> MCQuestion:
        """Shuffle ``[gt, *distractors]`` and assemble one question (GT pre-shuffle at idx 0)."""
        states = [gt_state, *distractors]
        imgs = [gt_img, *(d_imgs[env_idx] for d_imgs in distractor_imgs)]
        order = list(range(len(states)))
        self._rngs[env_idx].shuffle(order)
        return MCQuestion(
            initial_image=initial_img,
            action=action,
            candidate_images=[imgs[j] for j in order],
            candidate_states=[states[j] for j in order],
            correct_index=order.index(0),
            valid=valid,
        )

    def _capture_images(self) -> np.ndarray:
        """Read camera RGB ``(N, H, W, 3) uint8``. Must follow a render — buffer is overwritten on next step."""
        rgb = self.env.scene["camera"].data.output["rgb"][..., :3]
        if rgb.is_floating_point():
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8)
        return rgb.cpu().numpy()


# ---------------------------------------------------------------------------
# VLMForwardDynamicsMCEnv (VLM layer)
# ---------------------------------------------------------------------------


# Match a single capital letter as a standalone token.
_LETTER_RE: re.Pattern = re.compile(r"\b([A-Z])\b")


class VLMForwardDynamicsMCEnv(BaseVLMEnv):
    """VLM-layer FD-MC wrapper — single-turn MCQ over :class:`MCQuestion`.

    Inherits :class:`BaseVLMEnv` for the orchestrator boilerplate; single-turn
    flow: ``reset`` builds :class:`MCQuestion` payloads, ``step`` scores letter
    choices.
    """

    cfg: VLMForwardDynamicsMCEnvCfg

    def __init__(
        self,
        dyn_env: ForwardDynamicsMCEnv,
        cfg: VLMForwardDynamicsMCEnvCfg,
    ) -> None:
        super().__init__(dyn_env, cfg)
        self._questions: list[MCQuestion] = []
        # Keyed by variation_id (matches FD env) — B repeats share a seed.
        self._rngs: list[random.Random] = [
            random.Random(derive_seed(
                dyn_env.env.cfg.seed, "sample_random_action",
                dyn_env.env.variation_ids[i].item(),
            ))
            for i in range(dyn_env.num_envs)
        ]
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
    def null_action(self) -> str:
        return ""  # single-turn — never sent to step()

    @property
    def action_set(self) -> list[str]:
        n = self.env.cfg.sampler_cfg.num_distractors + 1
        return list(self.cfg.letters[:n])

    def get_system_prompt(self) -> str:
        """Inject ``{letters}`` / ``{n_choices}`` / ``{action_help}``; base appends ``<answer>`` instruction."""
        letters = self.action_set
        help_text = getattr(self.env.task_graph, "action_help", "") or ""
        block = f"Action vocabulary:\n{help_text.rstrip()}\n\n" if help_text.strip() else ""
        return super().get_system_prompt().format(
            letters=", ".join(letters),
            n_choices=len(letters),
            action_help=block,
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Random letter from ``action_set`` (used by ``RandomProxyAgent``)."""
        return self._rngs[env_idx].choice(self.action_set)

    def reset(self) -> tuple[dict, dict]:
        """Build questions via the FD env, format as VLM observations."""
        questions = self.env.reset()
        self._questions = questions
        letters = self.action_set
        return (
            {
                "image": [[q.initial_image, *q.candidate_images] for q in questions],
                "text": [_format_question(q, letters) for q in questions],
            },
            {
                "correct_index": [q.correct_index for q in questions],
                "action_name": [q.action.name for q in questions],
                "valid": [q.valid for q in questions],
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
                choice is not None and letters.index(choice) == self._questions[i].correct_index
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
    """Per-action accuracy on top of base success_rate / avg_reward; drops ``valid=False`` envs before all rate calculations."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        info = episode_info or {}
        valid = info.get("valid", [True] * len(trajectories))
        keep = [i for i, v in enumerate(valid) if v]
        n_invalid = len(trajectories) - len(keep)
        if n_invalid:
            trajectories = [trajectories[i] for i in keep]
            info = {k: [v[i] for i in keep] for k, v in info.items()}

        run = super().compute(trajectories, task_settings, info)
        run.scalars["n_invalid_envs"] = n_invalid
        action_names = info.get("action_name", [])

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
                "env_idx": keep[i],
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
    """Return the chosen letter — prefers ``<answer>X</answer>``, falls back to bare standalone letter."""
    if not text:
        return None
    for source in (extract_answer_tag(text), text):
        if not source:
            continue
        token = source.strip().upper()
        if token in letters:
            return token
        for m in _LETTER_RE.finditer(source):
            if m.group(1) in letters:
                return m.group(1)
    return None


def _format_question(q: MCQuestion, letters: list[str]) -> str:
    """Build user-turn text with one ``<IMAGE>`` placeholder per slot."""
    candidate_lines = "\n".join(
        f"  {letters[i]}: {IMAGE_PLACEHOLDER}" for i in range(len(q.candidate_images))
    )
    return (
        f"INITIAL scene:\n  {IMAGE_PLACEHOLDER}\n\n"
        f"ACTION: {q.action.name}\n\n"
        f"CANDIDATES (which one shows the scene AFTER the action?):\n"
        f"{candidate_lines}"
    )
