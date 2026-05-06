"""The ``<answer>...</answer>`` output protocol — both ends.

Producer side (prompt fragment + auto-appender) and consumer side (regex
extractor) share this contract: agents wrap their final choice in
``<answer>...</answer>``, and our parsers strip it back out. Keeping both ends
in one file makes the contract atomic.
"""

from __future__ import annotations

import re

ANSWER_TAG_INSTRUCTION: str = (
    "Output format: wrap your final answer in answer tags, "
    "e.g. <answer>...</answer>. The content inside must be exactly one "
    "valid action / choice."
)

_ANSWER_TAG_RE: re.Pattern = re.compile(
    r"<answer\s*>\s*(.*?)\s*</answer\s*>", re.IGNORECASE | re.DOTALL,
)


def extract_answer_tag(text: str) -> str | None:
    """Return the content of the last ``<answer>...</answer>`` tag, or ``None``.

    Last (not first) so a chain-of-thought that mentions ``<answer>`` mid-rationale
    doesn't pre-empt the actual answer block. Whitespace inside is stripped.
    """
    if not text:
        return None
    matches = _ANSWER_TAG_RE.findall(text)
    return matches[-1].strip() if matches else None


def with_answer_tag(template: str) -> str:
    """Append :data:`ANSWER_TAG_INSTRUCTION` unless the template already mentions ``<answer>``.

    Skipping when ``<answer>`` is present lets a task opt out (or customize the
    wording) by including the tag in its own template.
    """
    if "<answer>" in template.lower():
        return template
    sep = "" if template.endswith("\n\n") else ("\n" if template.endswith("\n") else "\n\n")
    return f"{template}{sep}{ANSWER_TAG_INSTRUCTION}"
