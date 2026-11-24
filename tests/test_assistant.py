import pytest

from pfa import analytics as A
from pfa import assistant as S
from pfa.config import SAMPLE_CSV, default_budgets
from pfa.ingestion import load_csv

MONTHS = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]


@pytest.fixture(scope="module")
def df():
    return load_csv(SAMPLE_CSV, SAMPLE_CSV.name)[0]


@pytest.mark.parametrize("q,intent,cat", [
    ("How much did I spend on food last month?", "category_spend", "Food & Dining"),
    ("Which category increased the most?", "top_increase", None),
    ("Did I exceed my transportation budget?", "budget_check", "Transportation"),
    ("What are my recurring expenses?", "recurring", None),
    ("Summarise my monthly cash flow.", "cashflow", None),
    ("Which spending categories changed significantly?", "significant_changes", None),
    ("What was my savings rate in March 2026?", "savings_rate", None),
    ("What were my largest expenses?", "largest_expenses", None),
    ("How much did I earn in 2025?", "income", None),
    ("Where does my money go?", "top_categories", None),
    ("What is my average monthly spending on groceries?", "average_spending", "Groceries"),
    ("random words", "unknown", None),
])
def test_intents(q, intent, cat):
    p = S.parse_question(q, MONTHS)
    assert p.intent == intent and p.category == cat


@pytest.mark.parametrize("q,start,end", [
    ("last month", "2026-06", "2026-06"), ("previous month", "2026-05", "2026-05"),
    ("in March 2026", "2026-03", "2026-03"), ("in march", "2026-03", "2026-03"), ("for 2025-08", "2025-08", "2025-08"),
    ("last 3 months", "2026-04", "2026-06"), ("in 2025", "2025-01", "2025-12"), ("overall", "2025-01", "2026-06"),
    ("in may 2025", "2025-05", "2025-05"),
])
def test_period_resolution(q, start, end):
    s, e, _, explicit = S.resolve_period(q, MONTHS)
    assert (s, e, explicit) == (start, end, True)


def test_may_as_verb_not_month():
    assert S.resolve_period("may I see my spending", MONTHS)[0] is None


def test_answers_match_analytics(df):
    b = default_budgets()
    a = S.ask(df, "How much did I spend on groceries in March 2026?", b)
    assert a.facts["net_spending"] == pytest.approx(A.category_totals(df, "2026-03", "2026-03")["Groceries"])
    a = S.ask(df, "What was my savings rate in July 2025?", b)
    assert a.facts["savings_rate_pct"] is None and "undefined" in a.text
    a = S.ask(df, "Did I exceed my transportation budget?", b)
    bv = A.budget_variance(df, b, "2026-06").set_index("category")
    assert a.facts["actual"] == pytest.approx(bv.loc["Transportation", "actual"])


def test_empty_data_handled():
    import pandas as pd
    a = S.ask(pd.DataFrame(columns=["date", "month", "amount", "transaction_type", "category"]), "cash flow?")
    assert "No transactions" in a.text
