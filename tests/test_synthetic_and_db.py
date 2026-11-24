import json
import os
import stat

import pandas as pd
import pytest

from pfa import db
from pfa.config import SAMPLE_CSV
from pfa.ingestion import load_csv
from pfa.synthetic import ACCOUNTS, MERCHANTS, generate


def test_generator_is_deterministic():
    a, _ = generate(123)
    b, _ = generate(123)
    c, _ = generate(124)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_committed_sample_matches_generator():
    df, _ = generate()
    disk = pd.read_csv(SAMPLE_CSV)
    assert len(df) == len(disk)
    assert (df["description"].values == disk["description"].values).all()


def test_synthetic_shape():
    df, meta = generate()
    assert (df["data_source"] == "SYNTHETIC").all() and meta["synthetic"]
    months = pd.to_datetime(df["date"]).dt.to_period("M").nunique()
    assert months == 18
    assert df["account_id"].nunique() >= 3 and set(df["account_id"]) <= set(ACCOUNTS)
    for t in ["income", "expense", "refund", "transfer"]:
        assert (df["transaction_type"] == t).any()
    for c in ["Subscriptions", "Shopping", "Food & Dining", "Transportation", "Utilities", "Education", "Credit Card Payment"]:
        assert (df["category"] == c).any()
    july = df[(df["date"].str.startswith("2025-07")) & (df["transaction_type"] == "income")]
    assert july.empty  # deliberate zero-income month


def test_cc_bill_payments_match_statements():
    df, _ = generate()
    cc = df[(df["account_id"] == "CC-001") & (df["transaction_type"] != "transfer")].copy()
    cc["ym"] = cc["date"].str[:7]
    stmt = (-cc.groupby("ym")["amount"].sum()).round(2)
    pays = df[(df["account_id"] == "CC-001") & (df["category"] == "Credit Card Payment")]
    pays_by = pays.set_index(pays["date"].str[:7])["amount"]
    # payment received in month M+1 equals the statement for month M
    assert pays_by.loc["2025-06"] == pytest.approx(stmt.loc["2025-05"])


def test_fictional_merchants_only():
    df, meta = generate()
    assert set(df.loc[df["transaction_type"].isin(["expense", "refund"]), "merchant"]) <= set(MERCHANTS)


def test_db_roundtrip_append_and_permissions(tmp_path):
    p = tmp_path / "t.db"
    eng = db.get_engine(p)
    df, rep = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    assert db.save_transactions(df, "replace", eng) == len(df)
    assert db.save_transactions(df, "append", eng) == 0  # all IDs already stored
    back = db.load_transactions(eng)
    assert len(back) == len(df) and back["amount"].sum() == pytest.approx(df["amount"].sum())
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    db.clear_transactions(eng)
    assert db.load_transactions(eng).empty


def test_budgets_storage_and_validation(tmp_path):
    eng = db.get_engine(tmp_path / "b.db")
    db.set_budgets({"Groceries": 9000, "Health": 0}, eng)
    assert db.get_budgets(eng) == {"Groceries": 9000.0}  # zero = no budget
    with pytest.raises(ValueError):
        db.set_budgets({"Groceries": -5}, eng)


def test_category_correction(tmp_path):
    eng = db.get_engine(tmp_path / "c.db")
    df, _ = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    db.save_transactions(df.head(5), "replace", eng)
    tid = df.iloc[0]["transaction_id"]
    assert db.update_categories({tid: "Health"}, eng) == 1
    row = db.load_transactions(eng).set_index("transaction_id").loc[tid]
    assert row["category"] == "Health" and row["category_source"] == "user"
