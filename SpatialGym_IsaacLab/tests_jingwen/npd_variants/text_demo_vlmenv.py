"""NPD text-only ablation VLM envs (V1 / V2).

Experimental — lives under ``tests_jingwen/``, never shipped. Subclasses the
shipped :class:`NovelPathDiscoveryVLMEnv` and overrides only the two
prompt-building methods, so the experiment touches zero source code.

- **V1 (demo-text):** turn-0 demo given as a text action sequence (no keyframe
  images); active turns (≥1) are byte-identical to the V0 baseline.
- **V2 (pure-text):** V1 + active turns drop the ``CURRENT view: <IMAGE>``
  clause, so the agent never receives any image at all.

A pure-removal ablation — V1/V2 give the agent strictly *less* than V0, never a
newly designed text modality.
"""

from __future__ import annotations

import numpy as np

from spatial_gym.environmental.novel_path_discovery.novel_path_discovery_env import (
    NovelPathDiscoveryEnv,
    NovelPathDiscoveryVLMEnv,
)
from spatial_gym.environmental.novel_path_discovery.novel_path_discovery_env_cfg import (
    NovelPathDiscoveryVLMEnvCfg,
)

_CURRENT_VIEW_MARK = "CURRENT view:"


def demo_action_sequence(labels: list[str]) -> str:
    """Reconstruct the demo's atomic action sequence from keyframe labels.

    ``_demo_labels`` is ``["Start state", "after <action>", ...,
    "after X (Goal state)"]``. A label ``after move_forward N`` represents N
    consecutive forward steps (``extract_keyframes`` merges forwards up to
    ``KEYFRAME_FORWARD_CAP``); ``after turn_X`` is one turn. Consecutive
    forwards are re-merged for a clean rendering, e.g.::

        turn_back, move_forward 3, turn_left, move_forward 2
    """
    atoms: list[str] = []
    for lbl in labels[1:]:  # skip "Start state"
        core = lbl.replace(" (Goal state)", "").strip()
        if core.startswith("after "):
            core = core[len("after "):]
        parts = core.split()
        if not parts:
            continue
        name = parts[0]
        if name == "move_forward":
            n = int(parts[1]) if len(parts) > 1 else 1
            atoms.extend(["move_forward"] * n)
        else:
            atoms.append(name)

    out: list[str] = []
    i = 0
    while i < len(atoms):
        if atoms[i] == "move_forward":
            j = i
            while j < len(atoms) and atoms[j] == "move_forward":
                j += 1
            cnt = j - i
            out.append("move_forward" if cnt == 1 else f"move_forward {cnt}")
            i = j
        else:
            out.append(atoms[i])
            i += 1
    return ", ".join(out)


def _strip_current_view(text: str) -> str:
    """Remove the trailing ``CURRENT view: <IMAGE>`` clause (V2 has no images)."""
    idx = text.find(_CURRENT_VIEW_MARK)
    return text[:idx].rstrip() if idx != -1 else text


class TextDemoNPDVLMEnv(NovelPathDiscoveryVLMEnv):
    """V1/V2 ablation VLM env. ``mode`` is ``"v1"`` or ``"v2"``."""

    def __init__(
        self,
        env: NovelPathDiscoveryEnv,
        cfg: NovelPathDiscoveryVLMEnvCfg,
        mode: str,
    ) -> None:
        super().__init__(env, cfg)
        if mode not in ("v1", "v2"):
            raise ValueError(f"mode must be 'v1' or 'v2', got {mode!r}")
        self._mode = mode

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """V1: no demo images (turn 0), current view kept (turn ≥1).

        V2: no images at all. Turn 0 is detected the same way the base does —
        ``episode_length_buf == 0`` (zero only right after reset).
        """
        batch = obs["image"]
        ep_lens = self.env.episode_length_buf.cpu().tolist()
        out: list[list[np.ndarray]] = []
        for i in range(self.num_envs):
            if self._mode == "v2" or ep_lens[i] == 0:
                out.append([])
            else:
                out.append([batch[i, -1].cpu().numpy()])
        return out

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Turn 0 → text demo; turn ≥1 → base feedback (V2 drops the image line)."""
        step = self.env.episode_length_buf[env_idx].item()
        if step == 0:
            L_demo = int(self.env._L_demo[env_idx].item())
            seq = demo_action_sequence(self.env._demo_labels[env_idx])
            return (
                f"DEMO (suboptimal, length {L_demo} steps):\n\n"
                f"Actions from Start to Goal: {seq}\n\n"
                "You are now at the Start state. Find a shorter path to the "
                "Goal cell."
            )
        text = super().format_observation(env_idx, info)
        return _strip_current_view(text) if self._mode == "v2" else text

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        """Parse-fail reminder; V2 drops the appended current-view image."""
        text = super().get_fail_prompt(env_idx, info)
        return _strip_current_view(text) if self._mode == "v2" else text
