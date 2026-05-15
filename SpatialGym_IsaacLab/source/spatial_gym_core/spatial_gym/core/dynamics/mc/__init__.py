"""MC-form dynamics building blocks — payload + distractor sampling.

Shared across MC-direction wrappers (forward / inverse / multi-step). Future
non-MC forms (e.g. free-form generation) won't import from here.
"""

from .distractors import DistractorSampler, DistractorSamplerCfg, RandomDistractorSampler
from .payload import MCQuestion

__all__ = [
    "DistractorSampler",
    "DistractorSamplerCfg",
    "MCQuestion",
    "RandomDistractorSampler",
]
