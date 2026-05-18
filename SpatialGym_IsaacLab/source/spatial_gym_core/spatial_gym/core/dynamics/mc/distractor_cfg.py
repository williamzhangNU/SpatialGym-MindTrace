"""Shared distractor-sampler config — used by both FD-MC and ID-MC sampler families.

Form-specific samplers live under the matching subpackage
(``forward_mc/distractors.py``, ``inverse_mc/distractors.py``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DistractorSamplerCfg:
    """Config for distractor sampling — shared by state and path samplers."""

    num_distractors: int = 3
    max_resamples: int = 20
