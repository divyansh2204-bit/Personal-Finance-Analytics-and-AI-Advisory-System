import pandas as pd
import pytest

from pfa.categorise import Categoriser, build_pipeline, income_category, rule_category, train_from_dataframe, transfer_category
from pfa.config import SAMPLE_CSV, UNCATEGORISED


def test_rules_generic_keywords():
    assert rule_category("UPI/DR/1/CITY PHARMACY/okfin") == "Health"
    assert rule_category("ELECTRICITY BILL PAYMENT") == "Utilities"
    assert rule_category("XYZQ 123") == UNCATEGORISED
    assert income_category("NEFT CR ACME SALARY MAR") == "Salary"
    assert transfer_category("ACH D- SOMEFUND SIP") == "Investments"
    assert transfer_category("CC BILL PAY") == "Credit Card Payment"


def test_rules_word_start_boundary():
    # "theatre" must not match the food keyword "eat"-like substrings; "coffee" must not be a fee
    assert rule_category("COFFEE HOUSE") == "Food & Dining"


def test_categoriser_strategies():
    df = pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False)
    pipe, meta = train_from_dataframe(df, "test")
    assert meta["n_rows"] > 500
    descs = ["ZAPPEAT ORDER 1234", "QWERTY UNKNOWN"]
    rules = Categoriser(strategy="rules").predict(descs)
    assert list(rules["category_source"]) == ["rule", "rule"]
    ml = Categoriser(model=pipe, strategy="ml", min_confidence=0.6).predict(descs)
    assert ml.iloc[0]["category"] == "Food & Dining" and ml.iloc[0]["category_source"] == "ml"
    assert ml.iloc[1]["category"] == UNCATEGORISED  # low confidence -> rules -> nothing


def test_train_requires_enough_data():
    with pytest.raises(ValueError):
        train_from_dataframe(pd.DataFrame({"description": ["a"], "category": ["Shopping"], "transaction_type": ["expense"]}), "x")


def test_pipeline_kinds():
    assert build_pipeline("nb") is not None
    with pytest.raises(ValueError):
        build_pipeline("svm")
