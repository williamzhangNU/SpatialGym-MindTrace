"""ID-MC metrics — shares all logic with :class:`BaseDynamicsMCMetrics`; only overrides per-env field names."""

from __future__ import annotations

from ..mc import BaseDynamicsMCMetrics


class InverseDynamicsMCMetrics(BaseDynamicsMCMetrics):
    """Per-env: ``gt_path / correct_letter / picked_letter`` (ID-flavored naming)."""

    info_action_key = "gt_path_name"
    per_env_action_field = "gt_path"
    per_env_correct_field = "correct_letter"
    per_env_picked_field = "picked_letter"
    summary_action_field = "gt_path"
