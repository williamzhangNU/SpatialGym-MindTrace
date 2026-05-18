"""MC-form dynamics building blocks — payloads, base classes, shared cfg.

Shared across MC-direction wrappers (forward / inverse / multi-step). Future
non-MC forms (e.g. free-form generation) won't import from here.

Form-specific samplers live one level down:
    * State distractors (FD-MC):  ``..forward_mc.distractors``
    * Path distractors (ID-MC):   ``..inverse_mc.distractors``
"""

from .base_metrics import BaseDynamicsMCMetrics
from .base_sim import BaseDynamicsMCEnv
from .base_vlm import BaseDynamicsMCVLMEnv
from .distractor_cfg import DistractorSamplerCfg
from .letter import parse_letter
from .payload import ForwardMCQuestion, InverseMCQuestion

__all__ = [
    "BaseDynamicsMCEnv",
    "BaseDynamicsMCMetrics",
    "BaseDynamicsMCVLMEnv",
    "DistractorSamplerCfg",
    "ForwardMCQuestion",
    "InverseMCQuestion",
    "parse_letter",
]
