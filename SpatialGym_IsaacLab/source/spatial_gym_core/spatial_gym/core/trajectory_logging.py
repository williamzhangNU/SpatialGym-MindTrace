"""Trajectory logging — save multi-turn VLM interaction histories to disk."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from .metrics import RunMetrics

# Standard file names within a run directory (shared with analyze.py)
METADATA_FILE = "metadata.json"
TRAJECTORIES_FILE = "trajectories.jsonl"
CONVERSATIONS_FILE = "conversations.jsonl"
SUMMARY_FILE = "summary.json"
PER_ENV_METRICS_FILE = "per_env_metrics.jsonl"

if TYPE_CHECKING:
    from .agents.vlm_agent import Conversation


def save_run(
    log_dir: str,
    task_name: str,
    agent_model: str,
    trajectories: list[list[dict]],
    conversations: list[Conversation],
    metadata: dict,
    metrics: RunMetrics,
    log_image_envs: int | None = None,
) -> Path:
    """Save a complete run to disk.

    Creates ``{log_dir}/{task_name}/{agent_model}/run_{timestamp}/``
    with metadata.json, trajectories.jsonl, conversations.jsonl,
    summary.json, per_env_metrics.jsonl (if non-empty), and images/.

    Args:
        log_dir: Root logging directory.
        task_name: Task identifier (e.g. "SpatialGym-MentalRotation-v0").
        agent_model: Agent model name (e.g. "gpt-5-mini" or "random").
        trajectories: Per-env trajectory records.
        conversations: Per-env conversation histories.
        metadata: Run metadata dict.
        metrics: Structured run metrics.
        log_image_envs: Save images for the first N envs only. None = all.

    Returns:
        Path to the created run directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Sanitize names for filesystem
    safe_task = task_name.replace("/", "_")
    safe_model = agent_model.replace("/", "_")
    run_dir = Path(log_dir).resolve() / safe_task / safe_model / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save images and get serializable conversations
    serialized_convs = _save_images(run_dir, conversations, log_image_envs)

    # Write files
    _write_json(run_dir / METADATA_FILE, metadata)
    _write_jsonl(run_dir / TRAJECTORIES_FILE, trajectories)
    _write_jsonl(run_dir / CONVERSATIONS_FILE, serialized_convs)
    _write_json(run_dir / SUMMARY_FILE, metrics.scalars)
    if metrics.per_env:
        _write_jsonl(run_dir / PER_ENV_METRICS_FILE, metrics.per_env)

    return run_dir


def _save_images(
    run_dir: Path,
    conversations: list[Conversation],
    log_image_envs: int | None = None,
) -> list[dict]:
    """Save images from conversations as PNGs, return serializable dicts.

    Each image is saved as ``images/env{env_id}_t{turn}_i{idx}.png``.
    The returned list mirrors the conversation structure with image arrays
    replaced by file paths (or ``"[image omitted]"`` for filtered envs).

    Args:
        run_dir: Run directory to save images in.
        conversations: Per-env conversation histories.
        log_image_envs: Save images for the first N envs only. None = all.
    """
    img_dir = run_dir / "images"
    img_dir.mkdir(exist_ok=True)

    serialized = []
    for env_id, conv in enumerate(conversations):
        save_img = log_image_envs is None or env_id < log_image_envs
        turn_counter = 0
        conv_dict: dict = {"env_id": env_id, "messages": []}
        for msg in conv:
            msg_dict: dict = {"role": msg.role, "content": []}
            img_counter = 0
            prev_text = ""
            for content in msg.content:
                if content.type == "image" and content.image is not None:
                    img_counter += 1
                    if "target" in prev_text.lower():
                        label = "target"
                    else:
                        label = str(img_counter)
                    if save_img:
                        filename = f"env{env_id}_t{turn_counter}_{label}.png"
                        filepath = img_dir / filename
                        Image.fromarray(content.image).save(filepath)
                        msg_dict["content"].append({
                            "type": "image",
                            "path": f"images/{filename}",
                        })
                    else:
                        msg_dict["content"].append({
                            "type": "image",
                            "path": "[image omitted]",
                        })
                else:
                    prev_text = content.text or ""
                    msg_dict["content"].append({
                        "type": "text",
                        "text": prev_text,
                    })
            conv_dict["messages"].append(msg_dict)
            if msg.role == "user":
                turn_counter += 1
        serialized.append(conv_dict)
    return serialized


def _write_json(path: Path, data: dict) -> None:
    """Write a JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _write_jsonl(path: Path, records: list) -> None:
    """Write a JSONL file (one JSON object per line)."""
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")
