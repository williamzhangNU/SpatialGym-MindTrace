"""FD-MC metrics — shares all logic with :class:`BaseDynamicsMCMetrics`; defaults already match FD's per-env naming."""

from __future__ import annotations

from ..mc import BaseDynamicsMCMetrics


class ForwardDynamicsMCMetrics(BaseDynamicsMCMetrics):
    """Per-env: ``action / correct_answer / parsed_action`` (matches base defaults)."""
