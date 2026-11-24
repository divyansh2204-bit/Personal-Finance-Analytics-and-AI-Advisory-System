import json

import pandas as pd

from conftest import make_raw
from pfa import analytics as A
from pfa.config import SAMPLE_CSV
from pfa.ingestion import load_csv, process


def _series(merchant, dates, amounts, cat="Subscriptions"):
    return [(f"{merchant}{i}", d, f"{merchant} PAYMENT", merchant, str(-a), "expense", "CC", cat)
            for i, (d, a) in enumerate(zip(dates, amounts))]


def test_detects_monthly_fixed_and_ignores_irregular():
    monthly = _series("StreamX", [f"2026-0{m}-07" for m in range(1, 7)], [499] * 6)
    irregular = _series("ShopY", ["2026-01-02", "2026-01-05", "2026-02-20", "2026-04-01", "2026-04-03", "2026-06-25"],
                        [100, 2500, 40, 900, 1500, 300], "Shopping")
    df, _ = process(make_raw(monthly + irregular), "r.csv")
    rec = A.detect_recurring(df)
    assert list(rec["merchant"]) == ["StreamX"]
    r = rec.iloc[0]
    assert r["frequency"] == "monthly" and r["amount_pattern"] == "fixed" and r["typical_amount"] == 499 and r["active"]


def test_variable_amount_and_stopped():
    util = _series("PowerCo", [f"2026-0{m}-12" for m in range(1, 7)], [900, 1500, 1800, 1300, 1000, 950], "Utilities")
    gym = _series("GymZ", ["2025-07-02", "2025-08-02", "2025-09-02", "2025-10-02"], [1800] * 4)
    df, _ = process(make_raw(util + gym), "r.csv")
    rec = A.detect_recurring(df).set_index("merchant")
    assert rec.loc["PowerCo", "amount_pattern"] == "variable"
    assert not rec.loc["GymZ", "active"]


def test_quarterly():
    q = _series("Society", ["2025-01-05", "2025-04-06", "2025-07-05", "2025-10-07", "2026-01-05"], [3000] * 5, "Rent & Housing")
    df, _ = process(make_raw(q), "r.csv")
    assert A.detect_recurring(df).iloc[0]["frequency"] == "quarterly"


def test_synthetic_recurring_matches_ground_truth():
    df, _ = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    truth = set(json.load(open(SAMPLE_CSV.parent / "generation_metadata.json"))["recurring_merchants_by_construction"])
    found = set(A.detect_recurring(df)["merchant"])
    assert found == truth
