"""Spatial Relation task — shared helpers (no Isaac Lab dependency)."""

from __future__ import annotations

import torch


def normalize_desc(desc: str) -> str:
    """Strip articles, normalise whitespace, lowercase."""
    desc = desc.lower().strip()
    for article in ("the ", "a ", "an "):
        if desc.startswith(article):
            desc = desc[len(article):]
    return " ".join(desc.split())


def match_target(desc: str, descriptions: list[str]) -> int:
    """Fuzzy-match a visual description to a target index.  ``-1`` if no match."""
    needle = normalize_desc(desc)
    for i, d in enumerate(descriptions):
        if normalize_desc(d) == needle:
            return i
    for i, d in enumerate(descriptions):
        norm = normalize_desc(d)
        if needle in norm or norm in needle:
            return i
    return -1


def read_bg_from_meta(
    entry: object, device: torch.device, table_height: float = 0.0,
) -> tuple[torch.Tensor, list[str]]:
    """Read background positions and descriptions from manifest meta.

    Args:
        entry: Manifest entry with ``meta["background_objects"]``.
        device: Torch device for the returned tensor.
        table_height: Z coordinate for background objects (typically TABLE_HEIGHT).

    Returns empty tensors when the background list is present but empty.
    """
    bg_meta = entry.meta["background_objects"]
    if not bg_meta:
        return torch.zeros(0, 3, device=device), []
    positions = torch.tensor(
        [[obj["position"][0], obj["position"][1], table_height] for obj in bg_meta],
        dtype=torch.float32, device=device,
    )
    return positions, [obj["description"] for obj in bg_meta]
