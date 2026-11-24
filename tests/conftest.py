import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation"))

from pfa.ingestion import process  # noqa: E402


def make_raw(rows):
    cols = ["transaction_id", "date", "description", "merchant", "amount", "transaction_type", "account_id", "category"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows]).astype(str)


@pytest.fixture
def small_df():
    """Hand-built ledger with exactly known answers (see test_analytics.py)."""
    rows = [
        # Jan 2026
        ("T1", "2026-01-31", "SALARY JAN", "Employer", "50000", "income", "SAV", "Salary"),
        ("T2", "2026-01-02", "RENT JAN", "Landlord", "-20000", "expense", "SAV", "Rent & Housing"),
        ("T3", "2026-01-05", "GROCER A", "Grocer A", "-3000", "expense", "CC", "Groceries"),
        ("T4", "2026-01-10", "FOOD A", "Cafe A", "-1000", "expense", "CC", "Food & Dining"),
        ("T5", "2026-01-12", "REFUND FOOD A", "Cafe A", "400", "refund", "CC", "Food & Dining"),
        ("T6", "2026-01-15", "TRF TO OWN A/C", "Own", "-5000", "transfer", "SAV", "Transfer"),
        ("T7", "2026-01-15", "TRF FROM OWN A/C", "Own", "5000", "transfer", "SAV2", "Transfer"),
        # Feb 2026: no income (zero-income month)
        ("T8", "2026-02-02", "RENT FEB", "Landlord", "-20000", "expense", "SAV", "Rent & Housing"),
        ("T9", "2026-02-06", "CC BILL PAY", "Own", "-3600", "transfer", "SAV", "Credit Card Payment"),
        ("T10", "2026-02-06", "PAYMENT RECEIVED", "Own", "3600", "transfer", "CC", "Credit Card Payment"),
        ("T11", "2026-02-07", "GROCER A", "Grocer A", "-4500", "expense", "CC", "Groceries"),
        # Mar 2026
        ("T12", "2026-03-31", "SALARY MAR", "Employer", "50000", "income", "SAV", "Salary"),
        ("T13", "2026-03-02", "RENT MAR", "Landlord", "-20000", "expense", "SAV", "Rent & Housing"),
        ("T14", "2026-03-20", "FOOD A", "Cafe A", "-2500", "expense", "CC", "Food & Dining"),
    ]
    df, rep = process(make_raw(rows), "small.csv")
    return df
