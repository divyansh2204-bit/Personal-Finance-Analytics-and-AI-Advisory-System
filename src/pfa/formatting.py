"""Display formatting (Indian digit grouping: ₹1,23,456)."""
from __future__ import annotations

import math


def group_indian(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def format_inr(x, decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    x = float(x)
    sign = "-" if x < 0 else ""
    v = round(abs(x), decimals)
    whole = int(v)
    frac = f"{v - whole:.{decimals}f}"[1:] if decimals else ""
    return f"{sign}₹{group_indian(whole)}{frac}"


def format_pct(x, decimals: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):.{decimals}f}%"
