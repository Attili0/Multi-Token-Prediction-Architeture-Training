"""Repetition-loop detector for model outputs (engine-agnostic, pure Python).

A response is a loop when either rule fires:

1. **Repeated sentence**: one sentence/line of at least ``MIN_UNIT_CHARS`` characters appears ``UNIT_REPEATS``
   times or more (the "Let me read lines 215-235." failure, where filler sentences vary around a fixed one).
2. **Periodic tail**: the text ends in the same block repeated back to back ``TAIL_REPEATS`` times or more,
   covering at least ``TAIL_MIN_CHARS`` characters (catches loops without sentence boundaries).

Digits are kept as they are, so enumerations such as "step 1 ... step 2 ..." do not count as repetition.
"""
from __future__ import annotations

import re
from collections import Counter

MIN_UNIT_CHARS = 25
UNIT_REPEATS = 8
TAIL_REPEATS = 4
TAIL_MIN_CHARS = 300
MAX_PERIOD = 1500
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")


def units(text: str) -> list[str]:
    """Normalised sentences/lines of ``text`` that are long enough to be meaningful."""
    parts = re.split(r"(?<=[.!?:。！？])\s+|\n+", text)
    out = (" ".join(p.split()).lower() for p in parts)
    return [u for u in out if len(u) >= MIN_UNIT_CHARS and re.search(r"[^\W\d_]{3}", u)]


def max_unit_repeats(text: str) -> tuple[int, str]:
    c = Counter(units(text))
    if not c:
        return 0, ""
    u, n = c.most_common(1)[0]
    return n, u


def tail_repeats(text: str) -> tuple[int, int]:
    """Return ``(repeats, period)`` of the best back-to-back repeated block at the end of ``text``."""
    s = text.rstrip()
    n = len(s)
    best = (1, 0)
    for p in range(8, min(MAX_PERIOD, n // 2) + 1):
        i = n - 1
        while i - p >= 0 and s[i] == s[i - p]:
            i -= 1
        covered = n - 1 - i + p
        reps = covered // p
        if reps >= TAIL_REPEATS and covered >= TAIL_MIN_CHARS and reps > best[0]:
            best = (reps, p)
    return best


def analyze(text: str, unit_repeats: int = UNIT_REPEATS) -> dict:
    n, unit = max_unit_repeats(text)
    reps, period = tail_repeats(text)
    return {"loop": n >= unit_repeats or reps >= TAIL_REPEATS, "unit_repeats": n,
            "unit": unit[:120] if n >= unit_repeats else "", "tail_repeats": reps, "tail_period": period,
            "cjk_chars": len(CJK.findall(text))}
