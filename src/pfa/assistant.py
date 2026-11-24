"""Natural-language Q&A over verified analytics.

Pipeline:  question -> intent + slots (rule-based parser; optional LLM router restricted
to a fixed intent list) -> facts computed with pandas (src/pfa/analytics.py) ->
deterministic answer text -> OPTIONAL local-LLM explanation of those facts -> grounding
check (every number in the LLM text must appear in the facts) -> if the check fails, the
deterministic answer is shown instead.

The LLM never computes figures and never sees raw transactions; it only sees the
aggregated facts for the question.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import analytics as A
from .config import EXPENSE_CATEGORIES, settings
from .formatting import format_inr as inr
from .formatting import format_pct as pct
from .grounding import check_grounding

INTENTS = ["category_spend", "total_spending", "top_increase", "top_decrease", "budget_check", "recurring",
           "cashflow", "significant_changes", "trend", "average_spending", "largest_expenses", "savings_rate",
           "income", "top_categories"]

CATEGORY_SYNONYMS = [
    (r"food delivery|eating out|restaurants?|dining|takeaway|food", "Food & Dining"),
    (r"grocer(y|ies)|kirana|vegetables|supermarket", "Groceries"),
    (r"transport(ation)?|travel|commut\w*|cabs?|taxi|fuel|petrol|metro", "Transportation"),
    (r"rent|housing|landlord|maintenance", "Rent & Housing"),
    (r"utilit(y|ies)|electricity|power bill|water bill|broadband|internet|mobile bill|gas", "Utilities"),
    (r"subscriptions?|streaming|gym|memberships?", "Subscriptions"),
    (r"shopping|clothes|clothing|electronics|online shopping", "Shopping"),
    (r"education|courses?|books?|tuition|classes|exam", "Education"),
    (r"health|medical|medicines?|pharmacy|doctor|clinic", "Health"),
    (r"entertainment|movies?|cinema|games?|gaming|concerts?", "Entertainment"),
    (r"insurance|premium", "Insurance"),
    (r"atm|cash(?! ?flow)", "Cash Withdrawal"),
    (r"fees|charges|bank charges", "Fees & Charges"),
]
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}
MONTH_ABBR = {m[:3]: i for m, i in MONTHS.items()}

EXAMPLE_QUESTIONS = [
    "How much did I spend on food last month?",
    "Which category increased the most?",
    "Did I exceed my transportation budget?",
    "What are my recurring expenses?",
    "Summarise my monthly cash flow.",
    "Which spending categories changed significantly?",
    "What was my savings rate in March 2026?",
    "What were my largest expenses?",
    "What is my average monthly spending?",
    "Where does my money go?",
]

SYSTEM_PROMPT = """You explain personal-finance analytics that a program has ALREADY computed and verified.
Rules:
1. Use ONLY the numbers that appear in FACTS or VERIFIED SUMMARY. Copy figures exactly as written there (e.g. ₹3,811, 12.5%).
2. Do NOT calculate anything new: no sums, differences, ratios, percentages, averages, projections or estimates.
3. Do not mention transaction IDs. Do not invent merchants, categories, dates or amounts.
4. If the facts do not answer the question, say that plainly.
5. This is an educational budgeting tool. Do not give investment, tax, legal or credit advice and do not recommend financial products.
6. Answer in 2-5 short sentences of plain English. Amounts are Indian rupees (₹)."""


# Questions asking for projections, hypotheticals or re-scaled figures. The figures for these do not exist in the
# computed facts, and an LLM tends to compute or misattribute them (see evaluation/results/grounding_results*.md),
# so they are answered deterministically with an explicit scope note and never sent to the LLM.
OUT_OF_SCOPE = re.compile(
    r"\b(will i|will my|next (year|month|quarter)|if (i|we) |would i|would my|forecast|predict|projection|project(ed)? |"
    r"per day|daily|per week|weekly average|per year|a year|annual(ly|ised|ized)?|yearly|in lakhs?|how many lakhs?)", re.I)
SCOPE_NOTE = ("Note: this tool reports verified historical figures only. It does not forecast, annualise, convert units "
              "or simulate hypothetical changes, so here is the closest computed result instead.")


# ---------------------------------------------------------------- data classes
@dataclass
class Parsed:
    intent: str
    category: str | None = None
    start: str | None = None
    end: str | None = None
    period_label: str = ""
    period_explicit: bool = False
    router: str = "rules"


@dataclass
class Answer:
    question: str
    intent: str
    facts: dict
    deterministic_text: str
    text: str                      # what to show the user
    source: str                    # "deterministic" | "llm" | "deterministic (LLM answer failed grounding)"
    llm_text: str | None = None
    grounded: bool | None = None
    unsupported_numbers: list = field(default_factory=list)
    llm_error: str | None = None
    router: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- helpers
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else round(f, 2)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime, date)):
        return o.strftime("%Y-%m-%d")
    return o


def detect_category(q: str) -> str | None:
    ql = q.lower()
    for pat, cat in CATEGORY_SYNONYMS:
        if re.search(r"\b(" + pat + r")\b", ql):
            return cat
    for cat in EXPENSE_CATEGORIES:
        if cat.lower() in ql:
            return cat
    return None


def resolve_period(q: str, months: list[str]) -> tuple[str | None, str | None, str, bool]:
    """Return (start, end, label, explicit). Relative terms are relative to the LATEST month in the data."""
    if not months:
        return None, None, "", False
    ql = q.lower()
    latest = months[-1]
    m = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", ql)
    if m:
        mm = f"{m.group(1)}-{m.group(2)}"
        return mm, mm, A.month_label(mm), True
    names = "|".join([m for m in MONTHS if m != "may"] + [a for a in MONTH_ABBR if a != "may"])  # "may" handled below
    m = re.search(r"\b(" + names + r")\b\.?,?\s*(20\d{2})?", ql) or \
        re.search(r"\b(?:in|for|during|of)\s+(may)\b\s*(20\d{2})?", ql) or re.search(r"\b(may)\s+(20\d{2})\b", ql)
    if m:
        mon = MONTHS.get(m.group(1)) or MONTH_ABBR.get(m.group(1)[:3])
        year = m.group(2)
        cands = [x for x in months if int(x[5:]) == mon and (not year or x[:4] == year)]
        if cands:
            return cands[-1], cands[-1], A.month_label(cands[-1]), True
        target = f"{year or months[-1][:4]}-{mon:02d}"
        return target, target, A.month_label(target) + " (no data)", True
    m = re.search(r"\b(?:last|past|previous)\s+(\d{1,2}|three|six|twelve|two)\s+months\b", ql)
    if m:
        n = {"two": 2, "three": 3, "six": 6, "twelve": 12}.get(m.group(1)) or int(m.group(1))
        sel = months[-n:]
        return sel[0], sel[-1], f"{A.month_label(sel[0])} – {A.month_label(sel[-1])}", True
    m = re.search(r"\b(?:in|for|during)\s+(20\d{2})\b", ql) or re.search(r"\b(20\d{2})\b", ql)
    if m:
        sel = [x for x in months if x[:4] == m.group(1)]
        if sel:
            return sel[0], sel[-1], f"{m.group(1)} ({A.month_label(sel[0])} – {A.month_label(sel[-1])})", True
    if re.search(r"\b(this year|year to date|ytd)\b", ql):
        sel = [x for x in months if x[:4] == latest[:4]]
        return sel[0], sel[-1], f"{latest[:4]} to date", True
    if re.search(r"\b(previous month|month before|prior month)\b", ql):
        p = A.previous_month(latest)
        return p, p, A.month_label(p), True
    if re.search(r"\b(last month|this month|latest month|recent month|current month)\b", ql):
        return latest, latest, A.month_label(latest), True
    if re.search(r"\b(overall|all time|in total|total so far|so far|entire|whole period|all months|ever)\b", ql):
        return months[0], months[-1], f"{A.month_label(months[0])} – {A.month_label(months[-1])}", True
    return None, None, "", False


def parse_question(q: str, months: list[str]) -> Parsed:
    ql = q.lower().strip()
    cat = detect_category(ql)
    start, end, label, explicit = resolve_period(ql, months)

    def has(p):
        return re.search(p, ql) is not None

    if has(r"budget|overspen|over spen|exceed"):
        intent = "budget_check"
    elif has(r"recurring|repeat(ing)? (payments|expenses)|regular payments|standing instruction|"
             r"what (are|r) my subscriptions|which subscriptions|subscriptions do i"):
        intent = "recurring"
    elif has(r"(increas|went up|rose|grew|jump|go up|gone up)\w*") and not has(r"significant|notabl"):
        intent = "top_increase"
    elif has(r"(decreas|went down|fell|dropp|reduc|go down|gone down)\w*") and not has(r"significant|notabl"):
        intent = "top_decrease"
    elif has(r"significant|notabl|unusual|anomal|spike|changed|change in spending|biggest changes"):
        intent = "significant_changes"
    elif has(r"trend|over time|trajectory|rising|getting (higher|worse)"):
        intent = "trend"
    elif has(r"average|avg|typical(ly)?|usual(ly)?|mean"):
        intent = "average_spending"
    elif has(r"largest|biggest (expense|purchase|transaction|spend)|highest (expense|purchase)|most expensive|"
             r"top \d* ?(expenses|purchases|transactions)|big purchases"):
        intent = "largest_expenses"
    elif has(r"savings? rate|how much did i save|did i save|saved|savings"):
        intent = "savings_rate"
    elif has(r"cash ?flow|summar|overview|how did i do|net (position|flow)|income (and|vs\.?|versus) (expenses|spending)"):
        intent = "cashflow"
    elif has(r"income|earn|salary|got paid|credited|inflow"):
        intent = "income"
    elif has(r"where (does|did) (my|the) money go|top categor|spen[dt] (the )?most|most money|biggest categor|"
             r"break ?down|by category|largest categor|which categor"):
        intent = "top_categories"
    elif has(r"spen[dt]|cost|expens|pay for|paid for|outflow"):
        intent = "category_spend" if cat else "total_spending"
    elif cat:
        intent = "category_spend"
    else:
        intent = "unknown"
    return Parsed(intent=intent, category=cat, start=start, end=end, period_label=label, period_explicit=explicit)


# ---------------------------------------------------------------- handlers
def _single_month(p: Parsed, months: list[str]) -> str:
    if p.start and p.start == p.end:
        return p.start
    return p.end or months[-1]


def _range(p: Parsed, months: list[str]) -> tuple[str, str, str]:
    if p.start:
        return p.start, p.end, p.period_label
    return months[0], months[-1], f"{A.month_label(months[0])} – {A.month_label(months[-1])}"


def h_category_spend(df, p, budgets, q):
    months = A.all_months(df)
    cat = p.category
    if p.start and p.start != p.end:
        s, e, label = p.start, p.end, p.period_label
    else:
        s = e = _single_month(p, months)
        label = A.month_label(s)
    sub = A.filter_df(df, s, e)
    rows = sub[(sub["category"] == cat) & sub["transaction_type"].isin(["expense", "refund"])]
    gross = float(-rows.loc[rows["transaction_type"] == "expense", "amount"].sum())
    refunds = float(rows.loc[rows["transaction_type"] == "refund", "amount"].sum())
    net = gross - refunds
    total = float(A.category_totals(df, s, e).sum())
    avg = A.average_monthly_spending(df)["by_category"].get(cat, 0.0)
    facts = {"category": cat, "period": label, "start_month": s, "end_month": e, "net_spending": net,
             "net_spending_display": inr(net), "gross_spending": gross, "refunds": refunds,
             "n_transactions": int((rows["transaction_type"] == "expense").sum()),
             "total_spending_all_categories": total, "total_spending_display": inr(total),
             "share_of_total_pct": round(net / total * 100, 1) if total > 0 else None,
             "category_monthly_average_all_data": avg, "category_monthly_average_display": inr(avg)}
    text = (f"In {label} you spent {inr(net)} on {cat} across {facts['n_transactions']} transactions"
            + (f" (after {inr(refunds)} of refunds)" if refunds else "") + ". ")
    if total > 0:
        text += f"That is {pct(facts['share_of_total_pct'])} of your total spending of {inr(total)}. "
    if s == e:
        text += f"Your average monthly {cat} spending across all data is {inr(avg)}."
    if cat == "Food & Dining" and re.search(r"\bfood\b", q.lower()) and not re.search(r"dining|restaurant|delivery|eating out", q.lower()):
        g = float(A.category_totals(df, s, e).get("Groceries", 0.0))
        facts["related_groceries_spending"] = g
        facts["related_groceries_display"] = inr(g)
        text += f" Note: 'food' was read as Food & Dining; Groceries were a separate {inr(g)}."
    return facts, text.strip()


def h_total_spending(df, p, budgets, q):
    months = A.all_months(df)
    if p.start and p.start != p.end:
        s, e, label = p.start, p.end, p.period_label
        pt = A.period_totals(df, s, e)
        facts = {"period": label, "expenses": pt["expenses"], "expenses_display": inr(pt["expenses"]),
                 "gross_expenses": pt["gross_expenses"], "refunds": pt["refunds"], "n_months": pt["n_months"]}
        return facts, (f"From {label} your total spending was {inr(pt['expenses'])} "
                       f"({inr(pt['gross_expenses'])} gross minus {inr(pt['refunds'])} refunds) over {pt['n_months']} months.")
    m = _single_month(p, months)
    ms = A.monthly_summary(df, sorted(set(months) | {m, A.previous_month(m)}))
    cur, prev = ms.loc[m], ms.loc[A.previous_month(m)]
    facts = {"month": A.month_label(m), "expenses": float(cur["expenses"]), "expenses_display": inr(cur["expenses"]),
             "gross_expenses": float(cur["gross_expenses"]), "refunds": float(cur["refunds"]),
             "previous_month": A.month_label(A.previous_month(m)), "previous_expenses": float(prev["expenses"]),
             "previous_expenses_display": inr(prev["expenses"])}
    return facts, (f"In {A.month_label(m)} your total spending (excluding transfers) was {inr(cur['expenses'])}, "
                   f"compared with {inr(prev['expenses'])} in {facts['previous_month']}.")


def _top_change(df, p, increase: bool):
    months = A.all_months(df)
    m = _single_month(p, months)
    mom = A.mom_changes(df, m)
    prev = mom.attrs["previous_month"]
    if mom.empty:
        return {"month": A.month_label(m)}, f"No category spending found for {A.month_label(m)} or {A.month_label(prev)}."
    ordered = mom.sort_values("abs_change", ascending=not increase)
    top = ordered.iloc[0]
    name = ordered.index[0]
    opp = mom.sort_values("abs_change", ascending=increase).iloc[0]
    opp_name = mom.sort_values("abs_change", ascending=increase).index[0]
    facts = {"month": A.month_label(m), "compared_with": A.month_label(prev), "category": name,
             "previous": float(top["previous"]), "current": float(top["current"]), "abs_change": float(top["abs_change"]),
             "pct_change": None if pd.isna(top["pct_change"]) else float(top["pct_change"]),
             "opposite_category": opp_name, "opposite_abs_change": float(opp["abs_change"]),
             "previous_display": inr(top["previous"]), "current_display": inr(top["current"]),
             "abs_change_display": inr(abs(top["abs_change"]))}
    word = "increased" if increase else "decreased"
    if (increase and top["abs_change"] <= 0) or (not increase and top["abs_change"] >= 0):
        return facts, f"No spending category {word} between {facts['compared_with']} and {facts['month']}."
    chg = "" if facts["pct_change"] is None else f", {pct(abs(facts['pct_change']))}"
    text = (f"Comparing {facts['month']} with {facts['compared_with']}, {name} {word} the most: from "
            f"{inr(top['previous'])} to {inr(top['current'])} ({inr(abs(top['abs_change']))}{chg}).")
    if facts["pct_change"] is None:
        text += " There was no spending in this category in the earlier month, so a percentage change is undefined."
    if (increase and opp["abs_change"] < 0) or (not increase and opp["abs_change"] > 0):
        text += f" The largest {'decrease' if increase else 'increase'} was {opp_name} ({inr(abs(opp['abs_change']))})."
    return facts, text


def h_top_increase(df, p, b, q):
    return _top_change(df, p, True)


def h_top_decrease(df, p, b, q):
    return _top_change(df, p, False)


def h_budget(df, p, budgets, q):
    months = A.all_months(df)
    m = _single_month(p, months)
    if not budgets:
        return {"month": A.month_label(m)}, "No budgets are set yet. Add monthly category budgets on the Budget Tracker page."
    bv = A.budget_variance(df, budgets, m)
    _, hist = A.budget_history(df, budgets)
    if p.category:
        row = bv[bv["category"] == p.category]
        if row.empty or pd.isna(row.iloc[0]["budget"]):
            spent = float(row.iloc[0]["actual"]) if not row.empty else 0.0
            return ({"month": A.month_label(m), "category": p.category, "actual": spent, "budget": None},
                    f"There is no budget set for {p.category}. Spending in {A.month_label(m)} was {inr(spent)}.")
        r = row.iloc[0]
        facts = {"month": A.month_label(m), "category": p.category, "budget": float(r["budget"]), "actual": float(r["actual"]),
                 "variance": float(r["variance"]), "used_pct": float(r["used_pct"]), "status": r["status"],
                 "budget_display": inr(r["budget"]), "actual_display": inr(r["actual"]),
                 "difference_display": inr(abs(r["variance"]))}
        if p.category in hist.index:
            facts["months_over_budget_history"] = int(hist.at[p.category, "months_over"])
            facts["months_in_history"] = int(hist.at[p.category, "months"])
        if r["status"] == "over budget":
            text = (f"Yes. In {facts['month']} you spent {inr(r['actual'])} on {p.category} against a budget of "
                    f"{inr(r['budget'])}, which is {inr(abs(r['variance']))} over ({pct(r['used_pct'])} of budget).")
        else:
            text = (f"No. In {facts['month']} you spent {inr(r['actual'])} on {p.category}, within the budget of "
                    f"{inr(r['budget'])} ({inr(r['variance'])} remaining, {pct(r['used_pct'])} used).")
        if "months_over_budget_history" in facts:
            text += (f" Against the current budget, {p.category} was over in {facts['months_over_budget_history']} of "
                     f"{facts['months_in_history']} months.")
        return facts, text
    over = bv[bv["status"] == "over budget"]
    facts = {"month": A.month_label(m), "n_budgets": int(bv["budget"].notna().sum()),
             "over_budget": [{"category": r.category, "budget": r.budget, "actual": r.actual, "over_by": -r.variance,
                              "over_by_display": inr(-r.variance)} for r in over.itertuples()]}
    if over.empty:
        return facts, f"In {facts['month']} all {facts['n_budgets']} budgeted categories were within budget."
    lst = "; ".join(f"{r.category} ({inr(r.actual)} vs {inr(r.budget)}, over by {inr(-r.variance)})" for r in over.itertuples())
    return facts, f"In {facts['month']}, {len(over)} of {facts['n_budgets']} budgeted categories were over budget: {lst}."


def h_recurring(df, p, b, q):
    rec = A.detect_recurring(df)
    if rec.empty:
        return {"recurring": []}, "No recurring expenses were detected with the current rules."
    act, ina = rec[rec["active"]], rec[~rec["active"]]
    tot = float(act["monthly_equivalent"].sum())
    facts = {"active_recurring": [{"merchant": r.merchant, "category": r.category, "frequency": r.frequency,
                                   "typical_amount": r.typical_amount, "typical_amount_display": inr(r.typical_amount),
                                   "pattern": r.amount_pattern} for r in act.itertuples()],
             "stopped_recurring": [{"merchant": r.merchant, "last_date": str(r.last_date)} for r in ina.itertuples()],
             "active_monthly_equivalent_total": tot, "active_monthly_equivalent_display": inr(tot)}
    lines = ", ".join(f"{r.merchant} ({r.frequency}, {inr(r.typical_amount)}"
                      + (", variable" if r.amount_pattern == "variable" else "") + ")" for r in act.itertuples())
    text = f"{len(act)} active recurring expenses detected: {lines}. Together they are about {inr(tot)} per month."
    if len(ina):
        text += " Appear to have stopped: " + ", ".join(f"{r.merchant} (last {r.last_date})" for r in ina.itertuples()) + "."
    return facts, text


def h_cashflow(df, p, b, q):
    months = A.all_months(df)
    ms = A.monthly_summary(df)
    if p.start and p.start != p.end:
        pt = A.period_totals(df, p.start, p.end)
        facts = {"period": p.period_label, **{k: pt[k] for k in ("income", "expenses", "net_cash_flow", "savings_rate_pct", "n_months")},
                 "zero_income_months": [A.month_label(x) for x in pt["zero_income_months"]]}
        sr = "undefined (no income)" if pt["savings_rate_pct"] is None else pct(pt["savings_rate_pct"])
        text = (f"From {p.period_label}: income {inr(pt['income'])}, spending {inr(pt['expenses'])}, net cash flow "
                f"{inr(pt['net_cash_flow'])}, savings rate {sr}.")
        if pt["zero_income_months"]:
            text += f" Months with no income: {', '.join(facts['zero_income_months'])}."
        return facts, text
    m = _single_month(p, months)
    if m not in ms.index:
        return {"month": A.month_label(m)}, f"There is no data for {A.month_label(m)}."
    r = ms.loc[m]
    neg = [A.month_label(x) for x in ms.index[ms["net_cash_flow"] < 0]]
    zero = [A.month_label(x) for x in ms.index[ms["income"] <= 0]]
    facts = {"month": A.month_label(m), "income": float(r["income"]), "expenses": float(r["expenses"]),
             "net_cash_flow": float(r["net_cash_flow"]),
             "savings_rate_pct": None if pd.isna(r["savings_rate_pct"]) else float(r["savings_rate_pct"]),
             "transfers_excluded": float(r["transfers_out_excluded"]),
             "average_monthly_income": float(ms["income"].mean()), "average_monthly_expenses": float(ms["expenses"].mean()),
             "average_monthly_net_cash_flow": float(ms["net_cash_flow"].mean()), "n_months": len(ms),
             "months_with_negative_cash_flow": neg, "months_with_zero_income": zero,
             "display": {"income": inr(r["income"]), "expenses": inr(r["expenses"]), "net": inr(r["net_cash_flow"]),
                         "avg_income": inr(ms["income"].mean()), "avg_expenses": inr(ms["expenses"].mean()),
                         "avg_net": inr(ms["net_cash_flow"].mean())}}
    sr = "undefined because there was no income" if facts["savings_rate_pct"] is None else pct(facts["savings_rate_pct"])
    text = (f"In {facts['month']}: income {inr(r['income'])}, spending {inr(r['expenses'])}, net cash flow "
            f"{inr(r['net_cash_flow'])}; savings rate {sr}. Own-account transfers, card bill payments and investments "
            f"({inr(r['transfers_out_excluded'])} out) are excluded. Across {len(ms)} months you averaged "
            f"{inr(ms['income'].mean())} income and {inr(ms['expenses'].mean())} spending per month "
            f"(average net {inr(ms['net_cash_flow'].mean())}).")
    if neg:
        text += f" Net cash flow was negative in: {', '.join(neg)}."
    if zero:
        text += f" No income was recorded in: {', '.join(zero)}."
    return facts, text


def h_significant(df, p, b, q):
    months = A.all_months(df)
    m = _single_month(p, months)
    mom = A.mom_changes(df, m)
    cfg = settings()["changes"]
    notable = mom[mom["notable"]]
    facts = {"month": A.month_label(m), "compared_with": A.month_label(mom.attrs["previous_month"]),
             "rule": {"min_abs_change_inr": cfg["min_abs_change_inr"], "min_pct_change": cfg["min_pct_change"]},
             "notable_changes": [{"category": c, "previous": r.previous, "current": r.current, "abs_change": r.abs_change,
                                  "pct_change": None if pd.isna(r.pct_change) else r.pct_change}
                                 for c, r in zip(notable.index, notable.itertuples())]}
    rule = (f"(rule of thumb used here: change of at least {inr(cfg['min_abs_change_inr'])} and at least "
            f"{pct(cfg['min_pct_change'], 0)}; this is a configurable heuristic, not a financial standard)")
    if notable.empty:
        return facts, f"No category changed notably between {facts['compared_with']} and {facts['month']} {rule}."
    parts = []
    for c, r in zip(notable.index, notable.itertuples()):
        d = "up" if r.abs_change > 0 else "down"
        pc = "" if pd.isna(r.pct_change) else f", {pct(abs(r.pct_change))}"
        parts.append(f"{c} {d} {inr(abs(r.abs_change))} ({inr(r.previous)} → {inr(r.current)}{pc})")
    return facts, f"Notable changes from {facts['compared_with']} to {facts['month']} {rule}: " + "; ".join(parts) + "."


def h_trend(df, p, b, q):
    tr = A.expense_trends(df)
    if tr.empty:
        return {}, "At least 3 months of data are needed to estimate a trend."
    tot = tr.loc["Total"]
    cats = tr.drop(index="Total")
    if p.category and p.category in cats.index:
        r = cats.loc[p.category]
        facts = {"category": p.category, "slope_per_month": float(r["slope_per_month"]), "mean": float(r["mean"]),
                 "n_months": int(r["n_months"])}
        d = "rising" if r["slope_per_month"] > 0 else "falling"
        return facts, (f"{p.category} spending is {d} by about {inr(abs(r['slope_per_month']))} per month on a straight-line "
                       f"fit over {int(r['n_months'])} months (average {inr(r['mean'])}/month). Linear fits are sensitive "
                       f"to one-off purchases.")
    up, down = cats.head(3), cats.sort_values("slope_per_month").head(3)
    facts = {"total_slope_per_month": float(tot["slope_per_month"]), "total_mean": float(tot["mean"]),
             "n_months": int(tot["n_months"]),
             "rising": {c: float(v) for c, v in up["slope_per_month"].items() if v > 0},
             "falling": {c: float(v) for c, v in down["slope_per_month"].items() if v < 0}}
    d = "rising" if tot["slope_per_month"] > 0 else "falling"
    text = (f"Over {int(tot['n_months'])} months, total spending is {d} by about {inr(abs(tot['slope_per_month']))} per month "
            f"on a straight-line fit (average {inr(tot['mean'])}/month).")
    if facts["rising"]:
        text += " Rising fastest: " + ", ".join(f"{c} (+{inr(v)}/month)" for c, v in facts["rising"].items()) + "."
    if facts["falling"]:
        text += " Falling: " + ", ".join(f"{c} ({inr(v)}/month)" for c, v in facts["falling"].items()) + "."
    return facts, text + " Linear fits are sensitive to one-off purchases."


def h_average(df, p, b, q):
    s, e, label = _range(p, A.all_months(df))
    av = A.average_monthly_spending(df, s, e)
    if p.category:
        v = av["by_category"].get(p.category, 0.0)
        return ({"category": p.category, "period": label, "average_monthly": v, "n_months": av["n_months"]},
                f"Your average monthly {p.category} spending over {label} ({av['n_months']} months) was {inr(v)}.")
    top = dict(list(av["by_category"].items())[:5])
    facts = {"period": label, "average_monthly_total": av["total"], "n_months": av["n_months"], "top_categories": top}
    return facts, (f"Your average monthly spending over {label} ({av['n_months']} months) was {inr(av['total'])}. "
                   "Largest categories on average: " + ", ".join(f"{c} {inr(v)}" for c, v in top.items()) + ".")


def h_largest(df, p, b, q):
    s, e, label = _range(p, A.all_months(df))
    n = int(m.group(1)) if (m := re.search(r"top (\d{1,2})", q.lower())) else 5
    le = A.largest_expenses(df, n, s, e)
    facts = {"period": label, "largest": [{"date": r.date, "merchant": r.merchant, "category": r.category,
                                           "amount": r.spend, "amount_display": inr(r.spend)} for r in le.itertuples()]}
    if le.empty:
        return facts, f"No expenses found for {label}."
    return facts, f"Largest expenses ({label}): " + "; ".join(
        f"{inr(r.spend)} at {r.merchant} ({r.category}) on {pd.Timestamp(r.date).strftime('%Y-%m-%d')}" for r in le.itertuples()) + "."


def h_savings(df, p, b, q):
    months = A.all_months(df)
    if p.start and p.start != p.end:
        pt = A.period_totals(df, p.start, p.end)
        sr = pt["savings_rate_pct"]
        facts = {"period": p.period_label, "income": pt["income"], "expenses": pt["expenses"],
                 "net_cash_flow": pt["net_cash_flow"], "savings_rate_pct": sr}
        srt = "undefined (no income)" if sr is None else pct(sr)
        return facts, (f"From {p.period_label} your savings rate was {srt}: net cash flow {inr(pt['net_cash_flow'])} on "
                       f"income of {inr(pt['income'])}.")
    m = _single_month(p, months)
    ms = A.monthly_summary(df)
    if m not in ms.index:
        return {"month": A.month_label(m)}, f"There is no data for {A.month_label(m)}."
    r = ms.loc[m]
    overall = A.period_totals(df)
    facts = {"month": A.month_label(m), "income": float(r["income"]), "net_cash_flow": float(r["net_cash_flow"]),
             "savings_rate_pct": None if pd.isna(r["savings_rate_pct"]) else float(r["savings_rate_pct"]),
             "overall_savings_rate_pct": overall["savings_rate_pct"], "overall_period": f"{A.month_label(months[0])} – {A.month_label(months[-1])}"}
    if facts["savings_rate_pct"] is None:
        text = (f"In {facts['month']} there was no income, so the savings rate is undefined; net cash flow was "
                f"{inr(r['net_cash_flow'])}.")
    else:
        text = (f"In {facts['month']} your savings rate was {pct(facts['savings_rate_pct'])} (net cash flow "
                f"{inr(r['net_cash_flow'])} on income of {inr(r['income'])}).")
    if overall["savings_rate_pct"] is not None:
        text += f" Over {facts['overall_period']} it was {pct(overall['savings_rate_pct'])}."
    return facts, text + " Savings rate here = (income − spending) / income; transfers to savings or investments count as saved."


def h_income(df, p, b, q):
    months = A.all_months(df)
    if p.start and p.start != p.end:
        s, e, label = p.start, p.end, p.period_label
    else:
        s = e = _single_month(p, months)
        label = A.month_label(s)
    sub = A.filter_df(df, s, e)
    inc = sub[sub["transaction_type"] == "income"]
    by = inc.groupby("category")["amount"].sum().round(2).sort_values(ascending=False).to_dict()
    tot = float(inc["amount"].sum())
    zero = [A.month_label(x) for x in A.monthly_summary(df).query("income <= 0").index if s <= x <= e]
    facts = {"period": label, "income": tot, "income_display": inr(tot), "by_category": by, "zero_income_months": zero}
    if tot == 0:
        return facts, f"No income was recorded in {label}."
    text = f"Income in {label} was {inr(tot)}: " + ", ".join(f"{c} {inr(v)}" for c, v in by.items()) + "."
    if zero:
        text += f" No income was recorded in: {', '.join(zero)}."
    return facts, text


def h_top_categories(df, p, b, q):
    months = A.all_months(df)
    if p.start:
        s, e, label = p.start, p.end, p.period_label
    else:
        s = e = months[-1]
        label = A.month_label(s)
    ct = A.category_totals(df, s, e)
    ct = ct[ct > 0]
    tot = float(ct.sum())
    top = ct.head(5)
    facts = {"period": label, "total_spending": tot, "total_display": inr(tot),
             "top_categories": [{"category": c, "amount": float(v), "share_pct": round(v / tot * 100, 1)} for c, v in top.items()]}
    if tot <= 0:
        return facts, f"No spending recorded for {label}."
    return facts, (f"In {label} you spent {inr(tot)} in total. Top categories: "
                   + ", ".join(f"{c} {inr(v)} ({pct(v / tot * 100)})" for c, v in top.items()) + ".")


HANDLERS = {
    "category_spend": h_category_spend, "total_spending": h_total_spending, "top_increase": h_top_increase,
    "top_decrease": h_top_decrease, "budget_check": h_budget, "recurring": h_recurring, "cashflow": h_cashflow,
    "significant_changes": h_significant, "trend": h_trend, "average_spending": h_average,
    "largest_expenses": h_largest, "savings_rate": h_savings, "income": h_income, "top_categories": h_top_categories,
}


# ---------------------------------------------------------------- orchestration
def llm_route(q: str, months: list[str], client) -> Parsed | None:
    """Ask the local LLM to map an unrecognised question onto the fixed intent list (no numbers involved)."""
    prompt = (f"Question: {q}\nChoose the best intent from {INTENTS} or 'unknown'. Choose category from "
              f"{EXPENSE_CATEGORIES} or null. Choose month as one of {months[-6:]} or 'all' or null.\n"
              'Reply as JSON: {"intent": ..., "category": ..., "month": ...}')
    try:
        raw = client.chat("You classify questions about personal finance analytics. Output JSON only.", prompt, json_mode=True)
        d = json.loads(raw)
    except Exception:
        return None
    intent = d.get("intent")
    if intent not in INTENTS:
        return None
    cat = d.get("category") if d.get("category") in EXPENSE_CATEGORIES else None
    mo = d.get("month")
    p = Parsed(intent=intent, category=cat, router="llm")
    if mo in months:
        p.start = p.end = mo
        p.period_label = A.month_label(mo)
        p.period_explicit = True
    elif mo == "all":
        p.start, p.end = months[0], months[-1]
        p.period_label = f"{A.month_label(months[0])} – {A.month_label(months[-1])}"
    return p


def compute(df: pd.DataFrame, question: str, budgets: dict | None = None, client=None) -> tuple[Parsed, dict, str]:
    months = A.all_months(df)
    if not months:
        return Parsed("unknown"), {}, "No transactions are loaded yet. Import a CSV or load the synthetic sample on the Data Management page."
    p = parse_question(question, months)
    if p.intent == "unknown" and client is not None:
        p = llm_route(question, months, client) or p
    if p.intent == "unknown":
        return p, {}, ("I can answer questions computed from your transactions, for example: "
                       + " / ".join(EXAMPLE_QUESTIONS[:6]))
    facts, text = HANDLERS[p.intent](df, p, budgets or {}, question)
    facts = _jsonable(facts)
    facts["_intent"] = p.intent
    facts["_data_window"] = f"{months[0]} to {months[-1]}"
    if p.start and p.end and (p.start not in months or p.end not in months):
        text += " (Requested period is outside the loaded data.)"
    return p, facts, text


def explain_with_llm(question: str, facts: dict, deterministic: str, client) -> str:
    user = (f"QUESTION: {question}\n\nFACTS (JSON, computed by the analytics engine):\n"
            f"{json.dumps(facts, ensure_ascii=False, indent=1)}\n\nVERIFIED SUMMARY:\n{deterministic}\n\n"
            "Write the answer for the user following the rules.")
    return client.chat(SYSTEM_PROMPT, user)


def ask(df: pd.DataFrame, question: str, budgets: dict | None = None, client=None, use_llm: bool = True) -> Answer:
    question = str(question or "").strip()[:500]
    p, facts, text = compute(df, question, budgets, client if use_llm else None)
    if facts and OUT_OF_SCOPE.search(question):
        text = f"{SCOPE_NOTE} {text}"
        return Answer(question=question, intent=p.intent, facts=facts, deterministic_text=text, text=text,
                      source="deterministic (out of scope for LLM)", router=p.router)
    ans = Answer(question=question, intent=p.intent, facts=facts, deterministic_text=text, text=text,
                 source="deterministic", router=p.router)
    if not use_llm or client is None or not facts:
        return ans
    try:
        llm_text = explain_with_llm(question, facts, text, client)
    except Exception as exc:  # LLM down mid-session: keep deterministic answer
        ans.llm_error = str(exc)[:300]
        return ans
    g = check_grounding(llm_text, facts, question)
    ans.llm_text, ans.grounded, ans.unsupported_numbers = llm_text, g.ok, g.unsupported
    if g.ok:
        ans.text, ans.source = llm_text, "llm"
    else:
        ans.source = "deterministic (LLM answer failed grounding)"
    return ans
