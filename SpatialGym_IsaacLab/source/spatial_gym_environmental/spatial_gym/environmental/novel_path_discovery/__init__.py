"""Novel Path Discovery task — gym registration (disabled until Phase C).

The env body is a pre-Phase-A skeleton (overrides ``_pre_physics_step``,
``_get_observations`` returns a stub) — instantiating it would crash. Phase
C rewrites the env from scratch; ``gym.register`` is re-enabled there.
"""
