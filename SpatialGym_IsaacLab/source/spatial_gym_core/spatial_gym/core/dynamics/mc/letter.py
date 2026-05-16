"""Single-letter answer parser shared by FD-MC and ID-MC VLM layers."""

from __future__ import annotations

import re

from ...utils.answer_tag import extract_answer_tag

# Match a single capital letter as a standalone token.
_LETTER_RE: re.Pattern = re.compile(r"\b([A-Z])\b")


def parse_letter(text: str, letters: list[str]) -> str | None:
    """Return the chosen letter — prefers ``<answer>X</answer>``, falls back to bare standalone letter."""
    if not text:
        return None
    for source in (extract_answer_tag(text), text):
        if not source:
            continue
        token = source.strip().upper()
        if token in letters:
            return token
        for m in _LETTER_RE.finditer(source):
            if m.group(1) in letters:
                return m.group(1)
    return None
