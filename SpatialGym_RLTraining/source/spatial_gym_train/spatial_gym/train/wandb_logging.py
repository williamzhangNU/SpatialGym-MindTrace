"""Wandb logging for SpatialGym rollouts — shared by verl train path and eval.

Consumes :class:`Rollout` (text-level, per-rollout) + optional per-rollout
PIL images. No local file I/O — verl's ``trainer.rollout_data_dir`` already
handles text-only jsonl dumps. No-op when no wandb run is active.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .rollout_collector import Rollout

if TYPE_CHECKING:
    from PIL import Image

TURN_TABLE_COLUMNS = [
    "step", "variation_id", "env_idx", "turn",
    "raw_text", "parsed_action", "reward",
    "terminated", "truncated", "success",
]
TRAJECTORY_TABLE_COLUMNS = [
    "step", "variation_id", "env_idx",
    "turn_count", "total_reward", "success", "format_failures",
    "first_image", "last_image",
]
GALLERY_TABLE_COLUMNS = [
    "step", "variation_id", "env_idx", "image_idx", "image",
]

# Cap raw_text length so a 200-step run with B=4 doesn't ship MBs of repeated CoT.
RAW_TEXT_MAX_CHARS = 400


def summarize_rollouts(rollouts: list[Rollout]) -> dict[str, float]:
    """Cheap scalars (always log, every step). Empty in → empty out (no NaN)."""
    if not rollouts:
        return {}
    n = len(rollouts)
    turn_counts = [r.turn_count for r in rollouts]
    total_turns = sum(turn_counts) or 1
    format_fails = sum(1 for r in rollouts for t in r.turns if not t["parsed_action"])
    first_turn_hits = sum(1 for r in rollouts if r.turns and r.turns[0]["success"])
    return {
        "rollout/success_rate": sum(1 for r in rollouts if r.success) / n,
        "rollout/mean_turns": sum(turn_counts) / n,
        "rollout/max_turns": max(turn_counts),
        "rollout/mean_reward": sum(r.reward for r in rollouts) / n,
        "rollout/format_failure_rate": format_fails / total_turns,
        "rollout/success_at_first": first_turn_hits / n,
    }


def select_diverse(rollouts: list[Rollout], max_envs: int) -> list[tuple[int, Rollout]]:
    """First ≤ ``max_envs`` rollouts, one per ``variation_id`` (mirrors evaluate.py
    ``--log_image_envs N`` semantics). Returns ``[(orig_idx, rollout), ...]`` so
    callers can index into a parallel ``images_per_rollout`` list.
    """
    picked: list[tuple[int, Rollout]] = []
    seen: set[int] = set()
    for i, r in enumerate(rollouts):
        if r.variation_id in seen:
            continue
        picked.append((i, r))
        seen.add(r.variation_id)
        if len(picked) >= max_envs:
            break
    return picked


def build_turn_table(rollouts: list[Rollout], step: int, max_envs: int):
    """Per-(env, turn) row. Capped to ``max_envs`` variation-diverse envs."""
    import wandb
    table = wandb.Table(columns=TURN_TABLE_COLUMNS)
    for _, r in select_diverse(rollouts, max_envs):
        for t in r.turns:
            table.add_data(
                step, r.variation_id, r.env_idx, t["turn"],
                _truncate(t["raw_text"], RAW_TEXT_MAX_CHARS),
                str(t["parsed_action"]),
                float(t["reward"]),
                bool(t["terminated"]), bool(t["truncated"]), bool(t["success"]),
            )
    return table


def build_trajectory_table(
    rollouts: list[Rollout],
    step: int,
    images_per_rollout: list[list[Image.Image]] | None,
    max_envs: int,
):
    """One row per rollout with first/last image. Capped to ``max_envs``."""
    import wandb
    table = wandb.Table(columns=TRAJECTORY_TABLE_COLUMNS)
    for orig_i, r in select_diverse(rollouts, max_envs):
        imgs = images_per_rollout[orig_i] if images_per_rollout else []
        first_img = wandb.Image(imgs[0]) if imgs else None
        last_img = wandb.Image(imgs[-1]) if len(imgs) > 1 else None
        format_fails = sum(1 for t in r.turns if not t["parsed_action"])
        table.add_data(
            step, r.variation_id, r.env_idx,
            r.turn_count, float(r.reward), bool(r.success), format_fails,
            first_img, last_img,
        )
    return table


def build_image_gallery_table(
    rollouts: list[Rollout],
    step: int,
    images_per_rollout: list[list[Image.Image]],
    max_envs: int,
):
    """One row per image — full trajectory dump for browsing in wandb's table UI.

    Use sparingly: K×B=16 envs × ~20 turns × ~1 image ≈ 320 image rows per call.
    Gate via ``save_artifact_freq`` (≥ 50 steps in practice).
    """
    import wandb
    table = wandb.Table(columns=GALLERY_TABLE_COLUMNS)
    for orig_i, r in select_diverse(rollouts, max_envs):
        for img_idx, img in enumerate(images_per_rollout[orig_i]):
            table.add_data(step, r.variation_id, r.env_idx, img_idx, wandb.Image(img))
    return table


def log_rollouts(
    rollouts: list[Rollout],
    *,
    step: int,
    images_per_rollout: list[list[Image.Image]] | None = None,
    prefix: str = "rollout",
    log_tables: bool = False,
    log_gallery: bool = False,
    max_envs: int = 4,
) -> None:
    """Push scalars (always) + tables (gated) to wandb.

    No-op when no wandb run is active. ``prefix`` separates train/val panels
    (mirrors verl's ``Tracking`` step alignment). ``log_tables`` gates the
    turn + trajectory (first/last image) tables; ``log_gallery`` gates the
    full per-image table — both honour ``max_envs`` (variation-diverse).
    """
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return

    scalars = summarize_rollouts(rollouts)
    payload: dict = {f"{prefix}/{k.split('/', 1)[1]}": v for k, v in scalars.items()}

    if log_tables and rollouts:
        payload[f"{prefix}/turns"] = build_turn_table(rollouts, step, max_envs)
        payload[f"{prefix}/trajectories"] = build_trajectory_table(
            rollouts, step, images_per_rollout, max_envs,
        )
    if log_gallery and rollouts and images_per_rollout:
        payload[f"{prefix}/image_gallery"] = build_image_gallery_table(
            rollouts, step, images_per_rollout, max_envs,
        )

    wandb.log(payload, step=step)


def _truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"
