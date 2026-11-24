"""Transaction categorisation: rule-based keyword baseline + optional TF-IDF classifier.

Rules live in configs/category_rules.json and use a generic banking vocabulary.
The ML model (if trained with scripts/train_classifier.py) is a TF-IDF (character +
word n-grams) logistic-regression pipeline. How the two are combined is controlled
by `strategy`, chosen from the held-out evaluation in evaluation/results/.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODELS_DIR, UNCATEGORISED, category_rules, settings

MODEL_PATH = MODELS_DIR / "category_classifier.joblib"
MODEL_META_PATH = MODELS_DIR / "category_classifier_meta.json"

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_LONG_DIGITS = re.compile(r"\d{3,}")


def normalise_text(text: str) -> str:
    """Lower-case, drop long digit runs (reference numbers), collapse punctuation to spaces."""
    t = str(text or "").lower()
    t = _LONG_DIGITS.sub(" ", t)
    return " ".join(_NON_ALNUM.sub(" ", t).split())


@lru_cache(maxsize=1)
def _compiled_rules():
    cfg = category_rules()

    def comp(rules):
        out = []
        for cat, kws in rules:
            pats = [re.compile(r"\b" + re.escape(normalise_text(k))) for k in kws if normalise_text(k)]
            out.append((cat, pats))
        return out

    return comp(cfg["rules"]), comp(cfg.get("income_rules", []))


def rule_category(description: str, merchant: str = "") -> str:
    text = normalise_text(f"{description} {merchant}")
    for cat, pats in _compiled_rules()[0]:
        if any(p.search(text) for p in pats):
            return cat
    return UNCATEGORISED


def income_category(description: str, merchant: str = "") -> str:
    text = normalise_text(f"{description} {merchant}")
    for cat, pats in _compiled_rules()[1]:
        if any(p.search(text) for p in pats):
            return cat
    return "Other Income"


TRANSFER_CC = re.compile(r"\b(cc bill|credit card payment|card dues|cc payment|payment received)", re.I)
TRANSFER_INVEST = re.compile(r"\b(sip|mutual fund|mf sip|amc|demat|brokerage)\b", re.I)


def transfer_category(description: str) -> str:
    d = str(description or "")
    if TRANSFER_CC.search(d):
        return "Credit Card Payment"
    if TRANSFER_INVEST.search(d):
        return "Investments"
    return "Transfer"


# ---------------------------------------------------------------- ML model
def build_pipeline(kind: str = "logreg"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import FeatureUnion, Pipeline

    feats = FeatureUnion([
        ("char", TfidfVectorizer(preprocessor=normalise_text, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(preprocessor=normalise_text, analyzer="word", ngram_range=(1, 2),
                                 min_df=1, sublinear_tf=True)),
    ])
    if kind == "nb":
        clf = ComplementNB(alpha=0.3)
    elif kind == "logreg":
        clf = LogisticRegression(max_iter=3000, C=10.0, class_weight="balanced")
    else:
        raise ValueError(kind)
    return Pipeline([("features", feats), ("clf", clf)])


def train_from_dataframe(df: pd.DataFrame, source: str, min_rows: int = 50, min_per_class: int = 3):
    """Train the TF-IDF + logistic-regression model on labelled spending rows.

    Only rows of type expense/refund with a real category (not Uncategorised) are used.
    Categories with fewer than `min_per_class` examples are dropped. Returns (pipeline, meta)
    or raises ValueError if there is not enough labelled data.
    """
    from datetime import datetime, timezone

    d = df[df["transaction_type"].isin(["expense", "refund"]) & (df["category"].fillna("") != "")
           & (df["category"] != UNCATEGORISED)]
    counts = d["category"].value_counts()
    keep = counts[counts >= min_per_class].index
    d = d[d["category"].isin(keep)]
    if len(d) < min_rows or d["category"].nunique() < 2:
        raise ValueError(f"Not enough labelled spending rows to train (have {len(d)}, need >= {min_rows}, 2+ categories).")
    pipe = build_pipeline("logreg").fit(d["description"].astype(str).tolist(), d["category"].tolist())
    meta = {"trained_at": datetime.now(timezone.utc).isoformat(), "source": source, "n_rows": int(len(d)),
            "categories": sorted(map(str, keep)), "model": "TF-IDF(char 2-5 + word 1-2) + LogisticRegression",
            "dropped_rare_categories": sorted(map(str, counts[counts < min_per_class].index))}
    return pipe, meta


def save_model(pipe, meta: dict) -> None:
    import joblib

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2))


def load_model(path: Path = MODEL_PATH):
    """Load the locally trained model. Only loads the file this project's own training script wrote."""
    if not path.exists():
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


@dataclass
class Categoriser:
    model: object | None = None
    strategy: str = "hybrid"     # "rules" | "ml" | "hybrid" (rules first, ML for Uncategorised)
    min_confidence: float = 0.40

    @classmethod
    def default(cls) -> "Categoriser":
        cfg = settings().get("classifier", {})
        strategy = cfg.get("strategy", "hybrid")
        model = load_model() if strategy != "rules" else None
        if model is None:
            strategy = "rules"
        return cls(model=model, strategy=strategy, min_confidence=float(cfg.get("min_confidence", 0.4)))

    def predict(self, descriptions, merchants=None) -> pd.DataFrame:
        desc = pd.Series(list(descriptions), dtype="object").fillna("")
        merch = pd.Series(list(merchants), dtype="object").fillna("") if merchants is not None else pd.Series([""] * len(desc))
        rules = [rule_category(d, m) for d, m in zip(desc, merch)]
        out = pd.DataFrame({"category": rules, "category_source": "rule", "confidence": np.nan})
        if self.model is None or self.strategy == "rules" or len(desc) == 0:
            return out
        proba = self.model.predict_proba(desc.tolist())
        classes = np.asarray(self.model.classes_)
        best = proba.argmax(axis=1)
        ml_cat, ml_conf = classes[best], proba[np.arange(len(best)), best]
        if self.strategy == "ml":
            use = ml_conf >= self.min_confidence
        else:  # hybrid: only where rules found nothing
            use = (out["category"].to_numpy() == UNCATEGORISED) & (ml_conf >= self.min_confidence)
        out.loc[use, "category"] = ml_cat[use]
        out.loc[use, "category_source"] = "ml"
        out.loc[use, "confidence"] = ml_conf[use]
        return out
