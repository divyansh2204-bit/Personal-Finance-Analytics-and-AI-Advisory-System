import math

import pytest

from pfa import analytics as A


def test_monthly_income(small_df):
    ms = A.monthly_summary(small_df)
    assert list(ms.index) == ["2026-01", "2026-02", "2026-03"]
    assert ms.loc["2026-01", "income"] == 50000
    assert ms.loc["2026-02", "income"] == 0
    assert ms.loc["2026-03", "income"] == 50000


def test_monthly_expenses_net_of_refunds(small_df):
    ms = A.monthly_summary(small_df)
    # Jan: 20000 + 3000 + 1000 gross, minus 400 refund
    assert ms.loc["2026-01", "gross_expenses"] == 24000
    assert ms.loc["2026-01", "refunds"] == 400
    assert ms.loc["2026-01", "expenses"] == 23600
    assert ms.loc["2026-02", "expenses"] == 24500


def test_transfers_excluded(small_df):
    ms = A.monthly_summary(small_df)
    # the 5000 own-account transfer and 3600 card bill payment are not income or expenses
    assert ms.loc["2026-01", "income"] == 50000
    assert ms.loc["2026-02", "expenses"] == 24500
    assert ms.loc["2026-02", "transfers_out_excluded"] == 3600
    assert A.period_totals(small_df)["income"] == 100000


def test_refund_reduces_category(small_df):
    ct = A.category_totals(small_df, "2026-01", "2026-01")
    assert ct["Food & Dining"] == 600
    assert "Transfer" not in ct.index and "Credit Card Payment" not in ct.index


def test_net_cash_flow_and_savings_rate(small_df):
    ms = A.monthly_summary(small_df)
    assert ms.loc["2026-01", "net_cash_flow"] == 26400
    assert ms.loc["2026-01", "savings_rate_pct"] == pytest.approx(52.8)
    assert math.isnan(ms.loc["2026-02", "savings_rate_pct"])  # zero income -> undefined
    assert ms.loc["2026-02", "net_cash_flow"] == -24500
    pt = A.period_totals(small_df)
    assert pt["zero_income_months"] == ["2026-02"]
    assert pt["savings_rate_pct"] == pytest.approx((100000 - 70600) / 100000 * 100)


def test_savings_rate_all_zero_income():
    from conftest import make_raw
    from pfa.ingestion import process
    df, _ = process(make_raw([("X1", "2026-01-03", "SHOP", "S", "-100", "expense", "A", "Shopping")]), "z.csv")
    assert A.period_totals(df)["savings_rate_pct"] is None


def test_category_totals(small_df):
    ct = A.category_totals(small_df)
    assert ct.to_dict() == {"Rent & Housing": 60000, "Groceries": 7500, "Food & Dining": 3100}


def test_budget_variance(small_df):
    bv = A.budget_variance(small_df, {"Groceries": 4000, "Food & Dining": 3000, "Health": 500}, "2026-02").set_index("category")
    g = bv.loc["Groceries"]
    assert g["actual"] == 4500 and g["variance"] == -500 and g["status"] == "over budget"
    assert g["variance_pct"] == pytest.approx(12.5) and g["used_pct"] == pytest.approx(112.5)
    assert bv.loc["Food & Dining", "status"] == "within budget" and bv.loc["Food & Dining", "actual"] == 0
    assert bv.loc["Rent & Housing", "status"] == "no budget"
    assert bv.loc["Health", "variance"] == 500


def test_budget_history(small_df):
    long, summ = A.budget_history(small_df, {"Groceries": 4000})
    assert summ.loc["Groceries", "months_over"] == 1
    assert summ.loc["Groceries", "months"] == 3


def test_mom_changes(small_df):
    mom = A.mom_changes(small_df, "2026-03")
    assert mom.loc["Food & Dining", "abs_change"] == 2500
    assert math.isnan(mom.loc["Food & Dining", "pct_change"])  # previous month 0 -> undefined %
    assert mom.loc["Groceries", "abs_change"] == -4500
    assert mom.loc["Groceries", "pct_change"] == -100
    assert bool(mom.loc["Groceries", "notable"]) and bool(mom.loc["Food & Dining", "notable"])
    assert mom.loc["Rent & Housing", "abs_change"] == 0 and not mom.loc["Rent & Housing", "notable"]


def test_average_monthly_spending_counts_zero_months(small_df):
    av = A.average_monthly_spending(small_df)
    assert av["n_months"] == 3
    assert av["total"] == pytest.approx((23600 + 24500 + 22500) / 3, abs=0.01)
    assert av["by_category"]["Food & Dining"] == pytest.approx(3100 / 3, abs=0.01)


def test_largest_expenses(small_df):
    le = A.largest_expenses(small_df, 2)
    assert list(le["spend"]) == [20000, 20000]
    assert le.iloc[0]["date"].strftime("%Y-%m") == "2026-01"


def test_missing_month_filled_with_zero():
    from conftest import make_raw
    from pfa.ingestion import process
    df, _ = process(make_raw([("A", "2026-01-05", "X", "M", "-100", "expense", "A", "Shopping"),
                              ("B", "2026-03-05", "X", "M", "-300", "expense", "A", "Shopping")]), "g.csv")
    ms = A.monthly_summary(df)
    assert list(ms.index) == ["2026-01", "2026-02", "2026-03"]
    assert ms.loc["2026-02", "expenses"] == 0
    assert A.average_monthly_spending(df)["total"] == pytest.approx(400 / 3, abs=0.01)


def test_expense_trend_slope():
    from conftest import make_raw
    from pfa.ingestion import process
    rows = [(f"T{i}", f"2026-0{i}-10", "X", "M", str(-(1000 + 100 * i)), "expense", "A", "Shopping") for i in range(1, 6)]
    df, _ = process(make_raw(rows), "t.csv")
    tr = A.expense_trends(df)
    assert tr.loc["Shopping", "slope_per_month"] == pytest.approx(100)


def test_sql_cross_check_matches_pandas(small_df, tmp_path):
    from pfa import db
    eng = db.get_engine(tmp_path / "x.db")
    db.save_transactions(small_df, engine=eng)
    sql = db.monthly_summary_sql(eng).set_index("month")
    ms = A.monthly_summary(small_df)
    for c in ("income", "expenses"):
        assert (sql[c] - ms[c]).abs().max() < 1e-6
