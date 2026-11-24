"""INDEPENDENT reference calculations for the benchmark.

Deliberately does NOT import anything from src/pfa. Works directly on the raw synthetic CSV
and its by-construction labels (transaction_type, category) with plain pandas, using a
different code path (string date prefixes, signed sums) from the app's analytics module.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "sample" / "synthetic_transactions.csv"
META = ROOT / "data" / "sample" / "generation_metadata.json"
BUDGETS = ROOT / "configs" / "default_budgets.json"
SETTINGS = ROOT / "configs" / "settings.toml"


def raw() -> pd.DataFrame:
    d = pd.read_csv(RAW)
    d["ym"] = d["date"].str.slice(0, 7)
    return d


def months(d) -> list[str]:
    lo, hi = d["date"].min()[:7], d["date"].max()[:7]
    out, y, m = [], int(lo[:4]), int(lo[5:])
    while f"{y:04d}-{m:02d}" <= hi:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def in_period(d, start, end):
    return d[(d["ym"] >= start) & (d["ym"] <= end)]


def spend(d, start, end, category=None) -> float:
    x = in_period(d, start, end)
    x = x[x["transaction_type"].isin(["expense", "refund"])]
    if category:
        x = x[x["category"] == category]
    return round(-float(x["amount"].sum()), 2)  # expenses negative, refunds positive -> net


def income(d, start, end) -> float:
    x = in_period(d, start, end)
    return round(float(x.loc[x["transaction_type"] == "income", "amount"].sum()), 2)


def net(d, start, end) -> float:
    return round(income(d, start, end) - spend(d, start, end), 2)


def savings_rate(d, start, end):
    i = income(d, start, end)
    return None if i <= 0 else round(net(d, start, end) / i * 100, 2)


def largest_expense(d):
    x = d[d["transaction_type"] == "expense"].sort_values("amount")
    r = x.iloc[0]
    return {"amount": round(-float(r["amount"]), 2), "merchant": r["merchant"], "date": r["date"]}


def category_spend_table(d, month):
    out = {}
    for c in sorted(d["category"].unique()):
        v = spend(d, month, month, c)
        if v != 0:
            out[c] = v
    return out


def prev_month(m):
    y, mo = int(m[:4]), int(m[5:])
    return f"{y - 1}-12" if mo == 1 else f"{y}-{mo - 1:02d}"


def changes(d, month):
    p = prev_month(month)
    cur, old = category_spend_table(d, month), category_spend_table(d, p)
    cats = set(cur) | set(old)
    return {c: round(cur.get(c, 0.0) - old.get(c, 0.0), 2) for c in cats}, cur, old


def notable(d, month):
    cfg = tomllib.load(open(SETTINGS, "rb"))["changes"]
    ch, cur, old = changes(d, month)
    out = []
    for c, v in ch.items():
        prev = old.get(c, 0.0)
        pctv = None if prev <= 0 else v / prev * 100
        if abs(v) >= cfg["min_abs_change_inr"] and (pctv is None or abs(pctv) >= cfg["min_pct_change"]):
            out.append(c)
    return sorted(out)


def budgets():
    return {k: float(v) for k, v in json.load(open(BUDGETS))["budgets"].items()}


def recurring_truth():
    meta = json.load(open(META))
    return sorted(meta["recurring_merchants_by_construction"])


def recurring_active_truth(d):
    # active = had a payment in the final two months of data (quarterly: final 4 months)
    last = months(d)[-1]
    out = []
    for m in recurring_truth():
        x = d[(d["merchant"] == m) & (d["transaction_type"] == "expense")]
        lastm = x["ym"].max()
        window = 4 if m in ("Greenwood Residency Owners Assn", "SMS Alert Charges") else 2
        ms = months(d)
        if lastm >= ms[-window]:
            out.append(m)
    return sorted(out)


def avg_monthly_spend(d):
    ms = months(d)
    return round(sum(spend(d, m, m) for m in ms) / len(ms), 2)


def negative_months(d):
    return [m for m in months(d) if net(d, m, m) < 0]
