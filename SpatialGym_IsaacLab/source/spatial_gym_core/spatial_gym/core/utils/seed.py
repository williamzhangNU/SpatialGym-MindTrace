"""Deterministic seed derivation using SHA-256."""

import hashlib


def derive_seed(root: int, purpose: str, index: int = 0) -> int:
    """Deterministic seed derivation using SHA-256. Pure function, no global state.

    Args:
        root: Root seed from config.
        purpose: String tag for the randomization domain (e.g. "asset", "pose").
        index: Optional sub-index (e.g. env_id).

    Returns:
        Deterministic integer seed in [0, 2**31).
    """
    digest = hashlib.sha256(f"{root}:{purpose}:{index}".encode()).digest()[:4]
    return int.from_bytes(digest, "big") % (2**31)
