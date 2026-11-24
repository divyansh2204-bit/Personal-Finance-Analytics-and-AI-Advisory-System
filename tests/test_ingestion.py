import math

import pandas as pd
import pytest

from conftest import make_raw
from pfa.config import SAMPLE_CSV
from pfa.ingestion import (IngestionError, export_safe, extract_merchant, load_csv, parse_amount, parse_dates,
                           process, read_csv_safely, strip_labels)

MESSY = SAMPLE_CSV.parent / "messy_upload_example.csv"


@pytest.mark.parametrize("raw,exp", [
    ("₹1,23,456.50", 123456.5), ("Rs. 500", 500), ("(250.00)", -250), ("1,200 DR", -1200), ("1,200 CR", 1200),
    ("-45", -45), ("+10.5", 10.5), ("INR 99", 99), (" 7 ", 7),
])
def test_parse_amount(raw, exp):
    assert parse_amount(raw) == pytest.approx(exp)


@pytest.mark.parametrize("raw", ["", "abc", "1.2.3", "nan", "-", None])
def test_parse_amount_invalid(raw):
    assert math.isnan(parse_amount(raw))


def test_parse_dates_day_first():
    parsed, fmt = parse_dates(pd.Series(["02/05/2026", "13/05/2026", "31/02/2026"]))
    assert fmt == "%d/%m/%Y"
    assert parsed.iloc[0] == pd.Timestamp("2026-05-02")
    assert pd.isna(parsed.iloc[2])


def test_column_validation_missing_required():
    with pytest.raises(IngestionError, match="Missing required"):
        process(pd.DataFrame({"date": ["2026-01-01"], "notes": ["x"]}), "bad.csv")


def test_file_level_validation():
    with pytest.raises(IngestionError):
        read_csv_safely(b"a,b\n1,2", "data.xlsx")
    with pytest.raises(IngestionError, match="binary"):
        read_csv_safely(b"\x00\x01\x02", "x.csv")
    with pytest.raises(IngestionError, match="limit"):
        read_csv_safely(b"a\n" + b"1\n" * (6 * 1024 * 1024), "big.csv")


def test_messy_bank_export():
    df, rep = load_csv(MESSY, MESSY.name)
    assert rep.column_mapping["description"] == "Narration"
    assert rep.column_mapping["debit"] == "Withdrawal Amt"
    assert rep.rows_rejected == 2
    msgs = {e["column"] for e in rep.errors}
    assert msgs == {"date", "amount"}
    assert rep.duplicates_removed == 3
    assert (df["description"] == "(no description)").sum() == 1
    assert df["transaction_id"].is_unique
    assert (df["amount"] < 0).sum() > 0 and (df["amount"] > 0).sum() > 0
    # reimporting the same file produces the same generated IDs (so append-mode can skip them)
    df2, _ = load_csv(MESSY, MESSY.name)
    assert list(df2["transaction_id"]) == list(df["transaction_id"])


def test_debit_and_credit_both_filled_rejected():
    raw = pd.DataFrame({"Date": ["2026-01-01"], "Narration": ["X"], "Debit": ["10"], "Credit": ["5"]})
    df, rep = process(raw, "x.csv")
    assert rep.rows_rejected == 1 and df.empty


def test_duplicate_ids_removed():
    rows = [("A", "2026-01-01", "X", "M", "-10", "expense", "S", "Shopping")] * 2
    df, rep = process(make_raw(rows), "d.csv")
    assert rep.duplicates_removed == 1 and len(df) == 1


def test_missing_values_filled():
    raw = pd.DataFrame({"date": ["2026-01-01"], "description": ["UPI/DR/123456789012/SOME SHOP/okfin/pay"], "amount": ["-50"]})
    df, rep = process(raw, "m.csv")
    r = df.iloc[0]
    assert r["account_id"] == "ACCOUNT-1" and r["payment_method"] == "UPI" and r["merchant"] == "Some Shop"
    assert r["transaction_id"].startswith("GEN-")
    assert any("no account" in w for w in rep.warnings)


def test_transfer_pair_identified_and_linked():
    raw = pd.DataFrame({
        "date": ["2026-01-05", "2026-01-06", "2026-01-07"],
        "description": ["CC BILL PAY XX4321", "PAYMENT RECEIVED - THANK YOU", "COFFEE SHOP"],
        "amount": ["-12000", "12000", "-200"], "account_id": ["SAV", "CC", "CC"]})
    df, rep = process(raw, "t.csv")
    t = df.set_index("description")
    assert t.loc["CC BILL PAY XX4321", "transaction_type"] == "transfer"
    assert t.loc["PAYMENT RECEIVED - THANK YOU", "transaction_type"] == "transfer"
    assert t.loc["PAYMENT RECEIVED - THANK YOU", "type_source"] == "pair_match"
    assert t.loc["CC BILL PAY XX4321", "transfer_group"] == t.loc["PAYMENT RECEIVED - THANK YOU", "transfer_group"] != ""
    assert t.loc["CC BILL PAY XX4321", "category"] == "Credit Card Payment"
    assert t.loc["COFFEE SHOP", "transaction_type"] == "expense"


def test_unrelated_equal_amounts_not_paired():
    raw = pd.DataFrame({"date": ["2026-01-05", "2026-01-05"], "description": ["BOOKSHOP", "FREELANCE INVOICE"],
                        "amount": ["-500", "500"], "account_id": ["SAV", "SAV2"]})
    df, _ = process(raw, "t.csv")
    assert set(df["transaction_type"]) == {"expense", "income"}


def test_refund_identified_and_inherits_category():
    raw = pd.DataFrame({"date": ["2026-01-05", "2026-01-12"], "description": ["KARTIFY ORDER", "REFUND KARTIFY 123"],
                        "merchant": ["Kartify", "Kartify"], "amount": ["-1500", "1500"], "account_id": ["CC", "CC"],
                        "category": ["Shopping", ""]})
    df, rep = process(raw, "r.csv")
    r = df.iloc[1]
    assert r["transaction_type"] == "refund" and r["category"] == "Shopping"
    assert rep.refunds_detected == 1


def test_refund_by_merchant_match_on_card():
    raw = pd.DataFrame({"date": ["2026-01-05", "2026-01-20"], "description": ["STYLEHUB", "STYLEHUB CR"],
                        "merchant": ["StyleHub", "StyleHub"], "amount": ["-900", "450"], "account_id": ["CC-1", "CC-1"]})
    df, _ = process(raw, "r.csv")
    assert df.iloc[1]["transaction_type"] == "refund" and df.iloc[1]["type_source"] == "refund_match"


def test_sign_corrected_for_positive_expenses():
    rows = [("A", "2026-01-01", "X", "M", "250", "expense", "S", "Shopping")]
    df, rep = process(make_raw(rows), "s.csv")
    assert df.iloc[0]["amount"] == -250
    assert any("sign" in w for w in rep.warnings)


def test_synthetic_type_inference_matches_labels():
    raw = read_csv_safely(SAMPLE_CSV, SAMPLE_CSV.name)
    df, _ = process(strip_labels(raw), "stripped.csv")
    truth = raw.set_index("transaction_id")["transaction_type"]
    got = df.set_index("transaction_id")["transaction_type"]
    assert (got == truth.loc[got.index]).mean() >= 0.99


def test_transfer_legs_balance_in_synthetic_data():
    df, _ = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    g = df[df["transfer_group"] != ""].groupby("transfer_group")["amount"].sum()
    assert len(g) > 50 and (g.abs() < 0.01).all()


def test_export_defuses_formulas():
    out = export_safe(pd.DataFrame({"d": ["=HYPERLINK(\"x\")", "-500", "@SUM(A1)", "ok"]}))
    assert list(out["d"]) == ["'=HYPERLINK(\"x\")", "-500", "'@SUM(A1)", "ok"]


def test_control_characters_and_length_cleaned():
    raw = pd.DataFrame({"date": ["2026-01-01"], "description": ["BAD\x00\x07TEXT" + "x" * 1000], "amount": ["-1"]})
    df, _ = process(raw, "c.csv")
    d = df.iloc[0]["description"]
    assert "\x00" not in d and len(d) <= 300


def test_extract_merchant():
    assert extract_merchant("POS 4443XXXX9955 CAREWELL BLR") == "Carewell"
    assert extract_merchant("Paid to Rydo Cabs") == "Rydo Cabs"
