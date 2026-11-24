"""Financial analytics on canonical transactions. Formulas are documented in docs/FINANCIAL_METRICS.md.

Conventions
-----------
* Income        = sum(amount) of rows with transaction_type == "income"
* Gross expense = -sum(amount) of rows with transaction_type == "expense"
* Refunds       = sum(amount) of rows with transaction_type == "refund" (credited in the refund's month)
* Expenses (net spending) = gross expense - refunds
* Transfers (own accounts, credit-card bill payments, investments) are excluded from all of the above.
* Net cash flow = income - expenses
* Savings rate  = net cash flow / income * 100, undefined (NaN) when income <= 0
* Months with no data inside the observed range are included with zeros.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import settings

SPEND_TYPES = ("expense", "refund")


# ---------------------------------------------------------------- helpers
def all_months(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    start, end = pd.to_datetime(df["date"]).min(), pd.to_datetime(df["date"]).max()
    return [str(p) for p in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")]


def latest_month(df: pd.DataFrame) -> str | None:
    m = all_months(df)
    return m[-1] if m else None


def previous_month(month: str) -> str:
    return str(pd.Period(month, freq="M") - 1)


def month_label(month: str) -> str:
    return pd.Period(month, freq="M").strftime("%B %Y")


def filter_df(df: pd.DataFrame, start: str | None = None, end: str | None = None,
              accounts=None, categories=None) -> pd.DataFrame:
    out = df
    if start:
        out = out[out["month"] >= start]
    if end:
        out = out[out["month"] <= end]
    if accounts:
        out = out[out["account_id"].isin(accounts)]
    if categories:
        out = out[out["category"].isin(categories)]
    return out


def partial_months(df: pd.DataFrame, slack_days: int = 3) -> list[str]:
    """First/last month flagged when data clearly starts late or ends early in that month."""
    if df.empty:
        return []
    d = pd.to_datetime(df["date"])
    out = []
    if d.min().day > 1 + slack_days:
        out.append(d.min().strftime("%Y-%m"))
    if d.max().day < d.max().days_in_month - slack_days:
        out.append(d.max().strftime("%Y-%m"))
    return sorted(set(out))


def _spend_amount(df: pd.DataFrame) -> pd.Series:
    """Positive spending contribution per row: expenses add, refunds subtract."""
    return -df["amount"].where(df["transaction_type"].isin(SPEND_TYPES), 0.0)


# ---------------------------------------------------------------- core metrics
def monthly_summary(df: pd.DataFrame, months: list[str] | None = None) -> pd.DataFrame:
    months = months or all_months(df)
    t = df["transaction_type"]
    agg = pd.DataFrame({
        "month": df["month"],
        "income": df["amount"].where(t == "income", 0.0),
        "gross_expenses": -df["amount"].where(t == "expense", 0.0),
        "refunds": df["amount"].where(t == "refund", 0.0),
        "transfers_out_excluded": -df["amount"].where((t == "transfer") & (df["amount"] < 0), 0.0),
    }).groupby("month").sum()
    agg = agg.reindex(months, fill_value=0.0)
    agg.index.name = "month"
    agg["expenses"] = agg["gross_expenses"] - agg["refunds"]
    agg["net_cash_flow"] = agg["income"] - agg["expenses"]
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["savings_rate_pct"] = np.where(agg["income"] > 0, agg["net_cash_flow"] / agg["income"] * 100.0, np.nan)
    cnt = df.groupby("month").size().reindex(months, fill_value=0)
    agg["n_transactions"] = cnt.astype(int)
    return agg.round(2)


def period_totals(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> dict:
    ms = monthly_summary(filter_df(df, start, end), [m for m in all_months(df)
                                                     if (not start or m >= start) and (not end or m <= end)])
    inc, exp = float(ms["income"].sum()), float(ms["expenses"].sum())
    return {
        "months": list(ms.index), "n_months": int(len(ms)),
        "income": round(inc, 2), "expenses": round(exp, 2), "gross_expenses": round(float(ms["gross_expenses"].sum()), 2),
        "refunds": round(float(ms["refunds"].sum()), 2), "net_cash_flow": round(inc - exp, 2),
        "savings_rate_pct": round((inc - exp) / inc * 100, 2) if inc > 0 else None,
        "zero_income_months": [m for m in ms.index if ms.at[m, "income"] <= 0],
    }


def category_by_month(df: pd.DataFrame, months: list[str] | None = None) -> pd.DataFrame:
    """Net spending (expenses - refunds) per month x category; missing combinations are 0."""
    months = months or all_months(df)
    s = df[df["transaction_type"].isin(SPEND_TYPES)]
    pv = pd.DataFrame({"month": s["month"], "category": s["category"], "spend": _spend_amount(s)}) \
        .pivot_table(index="month", columns="category", values="spend", aggfunc="sum", fill_value=0.0)
    pv = pv.reindex(months, fill_value=0.0)
    pv.index.name = "month"
    return pv.round(2)


def category_totals(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.Series:
    s = filter_df(df, start, end)
    s = s[s["transaction_type"].isin(SPEND_TYPES)]
    out = _spend_amount(s).groupby(s["category"]).sum().sort_values(ascending=False)
    return out.round(2)


def average_monthly_spending(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> dict:
    """Mean net spending per month across all months in range (months with zero spend count as 0)."""
    months = [m for m in all_months(df) if (not start or m >= start) and (not end or m <= end)]
    if not months:
        return {"total": 0.0, "by_category": {}, "n_months": 0}
    pv = category_by_month(filter_df(df, start, end), months)
    return {"total": round(float(pv.sum(axis=1).mean()), 2),
            "by_category": pv.mean().round(2).sort_values(ascending=False).to_dict(), "n_months": len(months)}


def mom_changes(df: pd.DataFrame, month: str | None = None) -> pd.DataFrame:
    """Category spending in `month` vs the previous calendar month."""
    month = month or latest_month(df)
    prev = previous_month(month)
    pv = category_by_month(df, sorted(set(all_months(df)) | {month, prev}))
    cur, old = pv.loc[month], pv.loc[prev]
    out = pd.DataFrame({"previous": old, "current": cur})
    out = out[(out["previous"] != 0) | (out["current"] != 0)]
    out["abs_change"] = (out["current"] - out["previous"]).round(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["pct_change"] = np.where(out["previous"] > 0, out["abs_change"] / out["previous"] * 100.0, np.nan).round(2)
    cfg = settings()["changes"]
    big_abs = out["abs_change"].abs() >= cfg["min_abs_change_inr"]
    big_pct = out["pct_change"].abs() >= cfg["min_pct_change"]
    out["notable"] = big_abs & (big_pct | out["pct_change"].isna())
    out.index.name = "category"
    out.attrs.update(month=month, previous_month=prev)
    return out.sort_values("abs_change", ascending=False)


def largest_expenses(df: pd.DataFrame, n: int = 10, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    s = filter_df(df, start, end)
    s = s[s["transaction_type"] == "expense"].copy()
    s["spend"] = -s["amount"]
    cols = ["transaction_id", "date", "merchant", "description", "category", "account_id", "spend"]
    return s.sort_values(["spend", "date"], ascending=[False, True]).head(n)[cols].reset_index(drop=True)


def expense_trends(df: pd.DataFrame, min_months: int = 3) -> pd.DataFrame:
    """Least-squares slope of monthly net spending (₹ per month) per category and in total."""
    pv = category_by_month(df)
    pv["__TOTAL__"] = pv.sum(axis=1)
    if len(pv) < min_months:
        return pd.DataFrame(columns=["slope_per_month", "mean", "slope_pct_of_mean", "n_months"])
    x = np.arange(len(pv), dtype=float)
    rows = {}
    for c in pv.columns:
        y = pv[c].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        mean = float(y.mean())
        rows["Total" if c == "__TOTAL__" else c] = {
            "slope_per_month": round(slope, 2), "mean": round(mean, 2),
            "slope_pct_of_mean": round(slope / mean * 100, 2) if mean > 0 else np.nan, "n_months": len(pv)}
    return pd.DataFrame(rows).T.sort_values("slope_per_month", ascending=False)


# ---------------------------------------------------------------- recurring detection
PERIODS = {"weekly": 7.0, "monthly": 30.44, "bi-monthly": 60.88, "quarterly": 91.31}


def detect_recurring(df: pd.DataFrame, include_transfers: bool = False) -> pd.DataFrame:
    """Detect series of payments to the same merchant at a regular interval.

    A merchant's expense series is recurring when
      * it has >= min_occurrences payments,
      * the median gap between payments is within `interval_tolerance` of a nominal period
        (weekly / monthly / bi-monthly / quarterly) and >= 75% of gaps are too, and
      * the coefficient of variation (std/mean) of amounts is <= 0.5
        ("fixed" amount if <= max_amount_cv, otherwise "variable", e.g. utility bills).
    """
    cfg = settings()["recurring"]
    types = ["expense", "transfer"] if include_transfers else ["expense"]
    s = df[df["transaction_type"].isin(types)].copy()
    if s.empty:
        return pd.DataFrame()
    s["spend"] = -s["amount"]
    s = s[s["spend"] > 0]
    data_end = pd.to_datetime(df["date"]).max()
    out = []
    for merchant, g in s.groupby(s["merchant"].fillna("").str.strip().str.lower()):
        if not merchant or merchant in ("unknown", "payment") or len(g) < cfg["min_occurrences"]:
            continue
        g = g.sort_values("date")
        gaps = g["date"].diff().dt.days.dropna().to_numpy(dtype=float)
        gaps = gaps[gaps > 0]
        if len(gaps) < cfg["min_occurrences"] - 1:
            continue
        med = float(np.median(gaps))
        period_name, period = min(PERIODS.items(), key=lambda kv: abs(med - kv[1]) / kv[1])
        tol = cfg["interval_tolerance"]
        if abs(med - period) / period > tol:
            continue
        if np.mean(np.abs(gaps - period) / period <= tol) < 0.75:
            continue
        amt = g["spend"].to_numpy(dtype=float)
        cv = float(np.std(amt) / np.mean(amt)) if np.mean(amt) > 0 else np.inf
        if cv > 0.5:
            continue
        last = g["date"].max()
        out.append({
            "merchant": g["merchant"].iloc[-1], "category": g["category"].mode().iloc[0],
            "frequency": period_name, "occurrences": int(len(g)),
            "typical_amount": round(float(np.median(amt)), 2), "last_amount": round(float(amt[-1]), 2),
            "amount_cv": round(cv, 3), "amount_pattern": "fixed" if cv <= cfg["max_amount_cv"] else "variable",
            "median_gap_days": round(med, 1), "first_date": g["date"].min().date(), "last_date": last.date(),
            "next_expected": (last + pd.to_timedelta(int(round(period)), unit="D")).date(),
            "active": bool((data_end - last).days <= 1.5 * period),
            "monthly_equivalent": round(float(np.median(amt)) * 30.44 / period, 2),
            "transaction_type": g["transaction_type"].iloc[-1],
        })
    if not out:
        return pd.DataFrame()
    return pd.DataFrame(out).sort_values(["active", "monthly_equivalent"], ascending=[False, False]).reset_index(drop=True)


# ---------------------------------------------------------------- budgets
def budget_variance(df: pd.DataFrame, budgets: dict[str, float], month: str | None = None) -> pd.DataFrame:
    """Budget vs actual for one month.

    variance      = budget - actual   (positive = under budget)
    variance_pct  = (actual - budget) / budget * 100
    used_pct      = actual / budget * 100
    status        = "over budget" if actual > budget else "within budget"; "no budget" when none is set.
    """
    month = month or latest_month(df)
    actual = category_totals(df, month, month)
    cats = sorted(set(budgets) | set(actual.index[actual != 0]))
    rows = []
    for c in cats:
        a = float(actual.get(c, 0.0))
        b = budgets.get(c)
        if b is None or b <= 0:
            rows.append({"category": c, "budget": np.nan, "actual": round(a, 2), "variance": np.nan,
                         "variance_pct": np.nan, "used_pct": np.nan, "status": "no budget"})
            continue
        rows.append({"category": c, "budget": round(float(b), 2), "actual": round(a, 2), "variance": round(b - a, 2),
                     "variance_pct": round((a - b) / b * 100, 2), "used_pct": round(a / b * 100, 2),
                     "status": "over budget" if a > b + 1e-9 else "within budget"})
    out = pd.DataFrame(rows)
    out.attrs["month"] = month
    return out


def budget_history(df: pd.DataFrame, budgets: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Actual spend vs the *current* budget for every month (budgets are not versioned over time).

    Returns (long table month x category, per-category summary with months over budget).
    """
    pv = category_by_month(df)
    rows = []
    for m in pv.index:
        for c, b in budgets.items():
            if b <= 0:
                continue
            a = float(pv.at[m, c]) if c in pv.columns else 0.0
            rows.append({"month": m, "category": c, "budget": b, "actual": round(a, 2), "variance": round(b - a, 2),
                         "over": a > b + 1e-9})
    long = pd.DataFrame(rows)
    if long.empty:
        return long, pd.DataFrame()
    summ = long.groupby("category").agg(months=("month", "count"), months_over=("over", "sum"),
                                        avg_actual=("actual", "mean"), budget=("budget", "first"))
    summ["avg_actual"] = summ["avg_actual"].round(2)
    summ["share_months_over_pct"] = (summ["months_over"] / summ["months"] * 100).round(1)
    return long, summ.sort_values("months_over", ascending=False)
