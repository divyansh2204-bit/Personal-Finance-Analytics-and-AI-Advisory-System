"""Grounding check: every number in an LLM answer must appear in the verified facts given to it.

A number in the answer is "supported" if it matches (in absolute value) a number in the
facts or the question within max(0.51, 0.5% of the fact). That allows rounding to whole
rupees, one-decimal percentages, and "₹1.33 lakh"-style rounding, but not invented figures.
Numbers written as words ("three") are not checked (documented limitation).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUM = re.compile(
    r"(?<![A-Za-z0-9_])(?:₹|rs\.?\s?|inr\s?)?[-−]?(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?\s*(%|percent|lakhs?|crores?|k\b)?",
    re.I)
_ID_LIKE = re.compile(r"\b[A-Z]{2,}-\d+\b")  # e.g. TXN-000728, SAV-001
_MULT = {"lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7, "k": 1e3}


def extract_numbers(text: str) -> list[float]:
    text = _ID_LIKE.sub(" ", str(text))
    out = []
    for m in _NUM.finditer(text):
        whole, frac, unit = m.group(1), m.group(2) or "", (m.group(3) or "").lower()
        v = float(whole.replace(",", "") + frac)
        v *= _MULT.get(unit, 1.0)
        out.append(v)
    return out


def _collect(obj, acc: list[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if obj == obj:  # not NaN
            acc.append(abs(float(obj)))
    elif isinstance(obj, str):
        acc.extend(extract_numbers(obj))
        acc.extend(float(x) for x in re.findall(r"\d+", obj))  # date/id components, e.g. 2025-11-14
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect(k, acc)
            _collect(v, acc)
    elif isinstance(obj, (list, tuple)):
        acc.append(float(len(obj)))
        for v in obj:
            _collect(v, acc)


def allowed_numbers(facts: dict, question: str = "") -> list[float]:
    acc: list[float] = []
    _collect(facts, acc)
    acc.extend(extract_numbers(question))
    return acc


@dataclass
class GroundingResult:
    ok: bool
    numbers: list[float] = field(default_factory=list)
    unsupported: list[float] = field(default_factory=list)


def check_grounding(answer: str, facts: dict, question: str = "") -> GroundingResult:
    allowed = allowed_numbers(facts, question)
    nums = extract_numbers(answer)
    bad = []
    for n in nums:
        n = abs(n)
        if not any(abs(n - a) <= max(0.51, 0.005 * a) for a in allowed):
            bad.append(n)
    return GroundingResult(ok=not bad, numbers=nums, unsupported=bad)
