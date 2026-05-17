"""Task-aware metric display schema shared by eval HTML generators.

Each entry maps a gym task ID to:
  - ``display_name``: title fragment shown in the HTML header
  - ``header_stats``: top-of-page aggregates from ``summary.json``
  - ``ep_meta_fields``: per-episode header line fields from ``per_env_metrics.jsonl``

Both lists are ``[(key, label, formatter)]``. ``success_rate`` is rendered
separately at the start of header_stats so the success badge styling is
consistent across tasks.
"""

from __future__ import annotations

from typing import Callable


def fmt_pct(v) -> str:
    return f"{v*100:.1f}%" if isinstance(v, (int, float)) else "—"


def fmt_num(v, prec: int = 3) -> str:
    return f"{v:.{prec}f}" if isinstance(v, (int, float)) else "—"


def fmt_int(v) -> str:
    return str(int(v)) if isinstance(v, (int, float)) else "—"


def fmt_bool(v) -> str:
    return "✓" if bool(v) else "✗"


def fmt_num1(v) -> str:
    return fmt_num(v, 1)


Schema = dict
TASK_SCHEMAS: dict[str, Schema] = {
    "SpatialGym-CameraRelocalization-v0": {
        "display_name": "Camera Relocalization",
        "header_stats": [
            ("avg_fov_iou", "avg FOV IoU", fmt_num),
            ("done_rate", "done rate", fmt_pct),
            ("avg_cost", "avg cost", fmt_num1),
            ("avg_num_actions", "avg #actions", fmt_num1),
            ("avg_efficiency", "avg efficiency", fmt_num),
        ],
        "ep_meta_fields": [
            ("fov_iou", "FOV IoU", fmt_num),
            ("submitted_done", "done", fmt_bool),
            ("bfs_distance", "BFS", fmt_int),
            ("total_cost", "Cost", fmt_int),
        ],
    },
    "SpatialGym-NovelPathDiscovery-v0": {
        "display_name": "Novel Path Discovery",
        "header_stats": [
            ("avg_score", "avg score", fmt_num),
            ("avg_path_eff", "avg path eff", fmt_num),
            ("avg_turn_eff", "avg turn eff", fmt_num),
            ("avg_steps", "avg steps", fmt_num1),
            ("avg_turns", "avg turns", fmt_num1),
        ],
        "ep_meta_fields": [
            ("score", "Score", fmt_num),
            ("steps", "Steps", fmt_int),
            ("L_opt", "L_opt", fmt_int),
            ("L_demo", "L_demo", fmt_int),
            ("turns", "Turns", fmt_int),
        ],
    },
}

DEFAULT_SCHEMA: Schema = {
    "display_name": "Evaluation",
    "header_stats": [],
    "ep_meta_fields": [],
}


def get_schema(task: str) -> Schema:
    return TASK_SCHEMAS.get(task, DEFAULT_SCHEMA)
