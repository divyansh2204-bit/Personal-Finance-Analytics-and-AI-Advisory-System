"""Evaluate rule-based vs ML categorisation on the SYNTHETIC dataset.

Two splits:
  * merchant-held-out (primary): test merchants never appear in training -> closer to
    the real situation of meeting new merchants.
  * random stratified (secondary): same merchants in train and test -> optimistic.

Methods: rules only, TF-IDF+LogisticRegression, TF-IDF+ComplementNB, hybrid
(rules first, ML for Uncategorised), ml_first (ML unless confidence < threshold, then rules).

Writes evaluation/results/classifier_report.md and classifier_metrics.json.
Usage: .venv/bin/python evaluation/evaluate_classifier.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfa.categorise import Categoriser, build_pipeline  # noqa: E402
from pfa.config import SAMPLE_CSV, UNCATEGORISED, settings  # noqa: E402

OUT = ROOT / "evaluation" / "results"
SEEDS = [0, 1, 2, 3, 4]


def load_spending() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False)
    return df[df["transaction_type"].isin(["expense", "refund"])].reset_index(drop=True)


def merchant_split(df: pd.DataFrame, seed: int, test_frac: float = 0.3):
    rng = np.random.default_rng(seed)
    test_merchants = []
    for cat, g in df.groupby("category"):
        ms = sorted(g["merchant"].unique())
        if len(ms) < 2:
            continue  # cannot hold out the only merchant of a category
        k = max(1, int(round(len(ms) * test_frac)))
        test_merchants += list(rng.choice(ms, size=k, replace=False))
    is_test = df["merchant"].isin(test_merchants)
    return df[~is_test], df[is_test], sorted(test_merchants)


def random_split(df: pd.DataFrame, seed: int):
    tr, te = train_test_split(df, test_size=0.3, random_state=seed, stratify=df["category"])
    return tr, te


def temporal_split(df: pd.DataFrame, cutoff: str = "2026-01-01"):
    """Train on 2025, test on Jan-Jun 2026: categorising a user's *future* transactions."""
    return df[df["date"] < cutoff], df[df["date"] >= cutoff]


def metrics(y_true, y_pred) -> dict:
    labels = sorted(set(y_true))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "uncategorised_rate": float(np.mean(np.asarray(y_pred) == UNCATEGORISED))}


def run_methods(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    min_conf = float(settings()["classifier"]["min_confidence"])
    X_te = test["description"].tolist()
    preds = {}
    # rules use the description only (no clean merchant column) for a fair comparison
    preds["rules"] = Categoriser(strategy="rules").predict(X_te)["category"].to_numpy()
    lr = build_pipeline("logreg").fit(train["description"], train["category"])
    nb = build_pipeline("nb").fit(train["description"], train["category"])
    preds["tfidf_logreg"] = lr.predict(X_te)
    preds["tfidf_complement_nb"] = nb.predict(X_te)
    preds["hybrid_rules_first"] = Categoriser(model=lr, strategy="hybrid", min_confidence=min_conf).predict(X_te)["category"].to_numpy()
    preds["ml_first_rules_fallback"] = Categoriser(model=lr, strategy="ml", min_confidence=min_conf).predict(X_te)["category"].to_numpy()
    return preds


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_spending()
    results = {"n_rows": int(len(df)), "n_categories": int(df["category"].nunique()),
               "n_merchants": int(df["merchant"].nunique()), "splits": {}}
    per_seed = {"merchant_held_out": [], "random_stratified": [], "temporal_2025_to_2026H1": []}
    detail = None
    for seed in SEEDS:
        for split_name in per_seed:
            if split_name == "merchant_held_out":
                tr, te, held = merchant_split(df, seed)
            elif split_name.startswith("temporal"):
                if seed != SEEDS[0]:
                    continue  # deterministic split: run once
                tr, te = temporal_split(df)
                held = []
            else:
                tr, te = random_split(df, seed)
                held = []
            preds = run_methods(tr, te)
            row = {"seed": seed, "n_train": len(tr), "n_test": len(te), "held_out_merchants": held}
            for name, p in preds.items():
                row[name] = metrics(te["category"].to_numpy(), p)
            per_seed[split_name].append(row)
            if seed == 0 and split_name == "merchant_held_out":
                detail = (te, preds)

    methods = ["rules", "tfidf_logreg", "tfidf_complement_nb", "hybrid_rules_first", "ml_first_rules_fallback"]
    summary = {}
    for split_name, rows in per_seed.items():
        summary[split_name] = {}
        for m in methods:
            summary[split_name][m] = {k: {"mean": float(np.mean([r[m][k] for r in rows])),
                                          "std": float(np.std([r[m][k] for r in rows]))}
                                      for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "uncategorised_rate")}
    results["splits"] = summary
    # confidence-threshold sweep for the hybrid (rules first, ML only where rules find nothing)
    sweep = {}
    for split_name in ("merchant_held_out", "temporal_2025_to_2026H1"):
        sweep[split_name] = {}
        fitted = []
        for seed in (SEEDS if split_name == "merchant_held_out" else SEEDS[:1]):
            tr, te = (merchant_split(df, seed)[:2] if split_name == "merchant_held_out" else temporal_split(df))
            fitted.append((build_pipeline("logreg").fit(tr["description"], tr["category"]), te))
        for strat in ("hybrid", "ml"):
            for thr in (0.0, 0.4, 0.5, 0.6, 0.8, 0.9):
                vals = []
                for lr, te in fitted:
                    pr = Categoriser(model=lr, strategy=strat, min_confidence=thr).predict(te["description"].tolist())
                    vals.append(metrics(te["category"].to_numpy(), pr["category"].to_numpy()))
                sweep[split_name][f"{strat}@{thr}"] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    results["hybrid_threshold_sweep"] = sweep
    results["per_seed"] = per_seed
    best = max(methods, key=lambda m: summary["merchant_held_out"][m]["macro_f1"]["mean"])
    results["best_method_merchant_held_out"] = best

    # per-class report and confusion matrix for seed 0, merchant-held-out, best method and rules
    te, preds = detail
    labels = sorted(set(te["category"]) | {UNCATEGORISED})
    lines = []
    for m in dict.fromkeys(("rules", best, "ml_first_rules_fallback")):
        p, r, f, s = precision_recall_fscore_support(te["category"], preds[m], labels=sorted(set(te["category"])), zero_division=0)
        per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=sorted(set(te["category"])))
        cm = pd.DataFrame(confusion_matrix(te["category"], preds[m], labels=labels), index=labels, columns=labels)
        cm.to_csv(OUT / f"confusion_matrix_{m}.csv")
        lines.append((m, per_class, cm))
    json.dump(results, open(OUT / "classifier_metrics.json", "w"), indent=2, default=float)

    # ---- markdown report
    md = ["# Categorisation evaluation (SYNTHETIC data)\n",
          "Generated by `evaluation/evaluate_classifier.py`. All numbers come from the synthetic dataset and "
          "**may not generalise to real bank data** (see docs/AI_SYSTEM.md and docs/PRIVACY_AND_LIMITATIONS.md).\n",
          f"- Spending rows (expense + refund): {results['n_rows']}, categories: {results['n_categories']}, "
          f"merchants: {results['n_merchants']}",
          f"- Seeds: {SEEDS}; mean ± std over seeds.",
          "- Rules see the description only; ML sees the description only (the clean `merchant` column is not used as a feature).\n"]
    for split_name in per_seed:
        md.append(f"## Split: {split_name}\n")
        md.append("| Method | Accuracy | Macro precision | Macro recall | Macro F1 | Uncategorised rate |")
        md.append("|---|---|---|---|---|---|")
        for m in methods:
            s = summary[split_name][m]
            md.append(f"| {m} | " + " | ".join(f"{s[k]['mean']:.3f} ± {s[k]['std']:.3f}" for k in
                                                ("accuracy", "macro_precision", "macro_recall", "macro_f1", "uncategorised_rate")) + " |")
        md.append("")
    md.append("## Confidence-threshold sweep (`hybrid@t`: rules first, ML only where rules return Uncategorised and p>=t; `ml@t`: ML first when p>=t, otherwise rules)\n")
    md.append("| Split | Strategy@threshold | Accuracy | Macro precision | Macro recall | Macro F1 | Uncategorised rate |")
    md.append("|---|---|---|---|---|---|---|")
    for split_name, d in sweep.items():
        for thr, v in d.items():
            md.append(f"| {split_name} | {thr} | {v['accuracy']:.3f} | {v['macro_precision']:.3f} | {v['macro_recall']:.3f} | "
                      f"{v['macro_f1']:.3f} | {v['uncategorised_rate']:.3f} |")
    md.append("")
    md.append(f"**Best macro F1 on merchant-held-out split: `{best}`.**\n")
    md.append(f"Held-out merchants (seed 0): {', '.join(per_seed['merchant_held_out'][0]['held_out_merchants'])}\n")
    for m, per_class, cm in lines:
        md.append(f"### Per-class metrics, merchant-held-out seed 0, `{m}`\n")
        md.append(per_class.round(3).to_markdown())
        md.append(f"\nConfusion matrix saved to `evaluation/results/confusion_matrix_{m}.csv` (rows = true, columns = predicted).\n")
    (OUT / "classifier_report.md").write_text("\n".join(md))
    return results


if __name__ == "__main__":
    res = main()
    for split, s in res["splits"].items():
        print(split)
        for m, v in s.items():
            print(f"  {m:26s} acc={v['accuracy']['mean']:.3f} macroF1={v['macro_f1']['mean']:.3f}±{v['macro_f1']['std']:.3f} "
                  f"P={v['macro_precision']['mean']:.3f} R={v['macro_recall']['mean']:.3f} uncat={v['uncategorised_rate']['mean']:.3f}")
    print("best:", res["best_method_merchant_held_out"])
    for split, d in res["hybrid_threshold_sweep"].items():
        for thr, v in d.items():
            print(f"  sweep {split} thr={thr}: acc={v['accuracy']:.3f} F1={v['macro_f1']:.3f} P={v['macro_precision']:.3f} uncat={v['uncategorised_rate']:.3f}")
