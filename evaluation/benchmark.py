"""Analytical benchmark: 29 questions with known answers on the SYNTHETIC dataset.

Known answers come from evaluation/oracle.py (independent pandas on the raw CSV and its
by-construction labels). App answers come from the assistant's computed facts.

Mode A ("labels provided"): the app ingests the CSV with its type/category labels -> tests
  the analytics + question-routing code.
Mode B ("labels stripped"): transaction_type and category are removed before ingestion, so
  the app must infer transfers/refunds/income and categorise spending itself (ML trained on
  2025 labels only, strategy ml@0.6). Questions about 2025 periods overlap the training data.

Every known answer is marked NEEDS HUMAN VERIFICATION: it was produced by code, and agreement
between two programs is evidence, not proof.

Usage: .venv/bin/python evaluation/benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation"))

import oracle as O  # noqa: E402
from pfa import assistant as S  # noqa: E402
from pfa.categorise import Categoriser, train_from_dataframe  # noqa: E402
from pfa.ingestion import process, read_csv_safely, strip_labels  # noqa: E402

OUT = ROOT / "evaluation" / "results"
STATUS = "NEEDS HUMAN VERIFICATION"


def lbl(ym: str) -> str:
    return pd.Period(ym, freq="M").strftime("%B %Y")


def build_questions(d: pd.DataFrame) -> list[dict]:
    b = O.budgets()
    last = O.months(d)[-1]
    ch, _, _ = O.changes(d, last)
    inc_cat = max(ch, key=lambda c: ch[c])
    dec_cat = min(ch, key=lambda c: ch[c])
    top_cat = max(O.category_spend_table(d, last).items(), key=lambda kv: kv[1])[0]
    le = O.largest_expense(d)
    Q = [
        ("Q01", "How much did I spend on food last month?", O.spend(d, last, last, "Food & Dining"), lambda f: f["net_spending"]),
        ("Q02", "How much did I spend on groceries in March 2026?", O.spend(d, "2026-03", "2026-03", "Groceries"), lambda f: f["net_spending"]),
        ("Q03", "How much did I spend on transportation in January 2026?", O.spend(d, "2026-01", "2026-01", "Transportation"), lambda f: f["net_spending"]),
        ("Q04", "How much did I spend on shopping in November 2025?", O.spend(d, "2025-11", "2025-11", "Shopping"), lambda f: f["net_spending"]),
        ("Q05", "How much did I spend on health in the last 6 months?", O.spend(d, "2026-01", "2026-06", "Health"), lambda f: f["net_spending"]),
        ("Q06", "How much did I spend in total in 2025?", O.spend(d, "2025-01", "2025-12"), lambda f: f["expenses"]),
        ("Q07", "What was my total spending last month?", O.spend(d, last, last), lambda f: f["expenses"]),
        ("Q08", "What was my income in July 2025?", O.income(d, "2025-07", "2025-07"), lambda f: f["income"]),
        ("Q09", "What was my income in August 2025?", O.income(d, "2025-08", "2025-08"), lambda f: f["income"]),
        ("Q10", "What was my income in 2025?", O.income(d, "2025-01", "2025-12"), lambda f: f["income"]),
        ("Q11", "What was my savings rate in March 2026?", O.savings_rate(d, "2026-03", "2026-03"), lambda f: f["savings_rate_pct"]),
        ("Q12", "What was my savings rate in July 2025?", O.savings_rate(d, "2025-07", "2025-07"), lambda f: f["savings_rate_pct"]),
        ("Q13", "What is my overall savings rate?", O.savings_rate(d, O.months(d)[0], last), lambda f: f["savings_rate_pct"]),
        ("Q14", "Summarise my cash flow for November 2025.", O.net(d, "2025-11", "2025-11"), lambda f: f["net_cash_flow"]),
        ("Q15", "Summarise my monthly cash flow.", O.net(d, last, last), lambda f: f["net_cash_flow"]),
        ("Q16", "What was my largest expense?", le["amount"], lambda f: f["largest"][0]["amount"]),
        ("Q17", "Which merchant was my largest expense at?", le["merchant"], lambda f: f["largest"][0]["merchant"]),
        ("Q18", "Did I exceed my transportation budget?", O.spend(d, last, last, "Transportation") > b["Transportation"],
         lambda f: f["status"] == "over budget"),
        ("Q19", "Did I exceed my groceries budget in March 2026?", O.spend(d, "2026-03", "2026-03", "Groceries") > b["Groceries"],
         lambda f: f["status"] == "over budget"),
        ("Q20", "Which category increased the most?", inc_cat, lambda f: f["category"]),
        ("Q21", "Which category decreased the most?", dec_cat, lambda f: f["category"]),
        ("Q22", "What are my recurring expenses?", O.recurring_active_truth(d),
         lambda f: sorted(x["merchant"] for x in f["active_recurring"])),
        ("Q23", "What is my average monthly spending?", O.avg_monthly_spend(d), lambda f: f["average_monthly_total"]),
        ("Q24", "Where does my money go?", top_cat, lambda f: f["top_categories"][0]["category"]),
        ("Q25", "Which spending categories changed significantly?", O.notable(d, last),
         lambda f: sorted(x["category"] for x in f["notable_changes"])),
        ("Q26", "In which months was my net cash flow negative?", [lbl(m) for m in O.negative_months(d)],
         lambda f: f["months_with_negative_cash_flow"]),
        ("Q27", "How much did I spend on rent in December 2025?", O.spend(d, "2025-12", "2025-12", "Rent & Housing"),
         lambda f: f["net_spending"]),
        # Q28-Q29 target months where mode-B categorisation is known to make mistakes (sensitivity check)
        ("Q28", "How much did I spend on subscriptions in May 2026?", O.spend(d, "2026-05", "2026-05", "Subscriptions"),
         lambda f: f["net_spending"]),
        ("Q29", "How much did I spend on education in February 2026?", O.spend(d, "2026-02", "2026-02", "Education"),
         lambda f: f["net_spending"]),
    ]
    return [{"id": i, "question": q, "known_answer": a, "extract": ex} for i, q, a, ex in Q]


def agree(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 0.011
    return a == b


def run_mode(df_app: pd.DataFrame, questions: list[dict]) -> list[dict]:
    out = []
    budgets = O.budgets()
    for q in questions:
        p, facts, text = S.compute(df_app, q["question"], budgets)
        try:
            val = q["extract"](facts)
        except Exception as exc:  # wrong intent / missing key
            val = f"<error: {type(exc).__name__}: {exc}>"
        out.append({"intent": p.intent, "app_answer": val, "agrees": agree(q["known_answer"], val), "app_text": text})
    return out


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    d = O.raw()
    qs = build_questions(d)
    raw = read_csv_safely(O.RAW, O.RAW.name)
    df_a, _ = process(raw, "benchmark_A")
    train = raw[raw["date"] < "2026-01-01"]
    pipe, _ = train_from_dataframe(train, "benchmark 2025 labels")
    df_b, _ = process(strip_labels(raw), "benchmark_B", Categoriser(model=pipe, strategy="ml", min_confidence=0.6))
    ra, rb = run_mode(df_a, qs), run_mode(df_b, qs)
    rows = []
    for q, a, b in zip(qs, ra, rb):
        rows.append({"id": q["id"], "question": q["question"], "known_answer": q["known_answer"],
                     "status": STATUS, "intent": a["intent"],
                     "mode_A_answer": a["app_answer"], "mode_A_agrees": a["agrees"],
                     "mode_B_answer": b["app_answer"], "mode_B_agrees": b["agrees"], "mode_A_text": a["app_text"]})
    res = {"n_questions": len(rows),
           "mode_A_agreement": sum(r["mode_A_agrees"] for r in rows),
           "mode_B_agreement": sum(r["mode_B_agrees"] for r in rows), "rows": rows}
    json.dump(res, open(OUT / "benchmark_results.json", "w"), indent=2, default=str, ensure_ascii=False)
    json.dump([{"id": r["id"], "question": r["question"], "known_answer": r["known_answer"], "status": STATUS} for r in rows],
              open(ROOT / "evaluation" / "benchmark_questions.json", "w"), indent=2, default=str, ensure_ascii=False)

    def fmt(v):
        return json.dumps(v, ensure_ascii=False, default=str) if not isinstance(v, str) else v

    md = ["# Analytical benchmark (SYNTHETIC data)\n",
          "Known answers: `evaluation/oracle.py`, independent pandas on the raw CSV (does not import `src/pfa`). "
          "App answers: facts computed by `pfa.assistant.compute`. **Every known answer is marked "
          f"{STATUS}**: two programs agreeing is evidence, not proof.\n",
          f"- Mode A (labels provided): **{res['mode_A_agreement']}/{len(rows)}** agree",
          f"- Mode B (type/category labels stripped; app infers them; ML trained on 2025 labels only): "
          f"**{res['mode_B_agreement']}/{len(rows)}** agree\n",
          "| ID | Question | Known answer | Mode A | Mode B | Status |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['question']} | {fmt(r['known_answer'])} | {'✅' if r['mode_A_agrees'] else '❌ ' + fmt(r['mode_A_answer'])} | "
                  f"{'✅' if r['mode_B_agrees'] else '❌ ' + fmt(r['mode_B_answer'])} | {r['status']} |")
    (OUT / "benchmark_results.md").write_text("\n".join(md) + "\n")
    return res


if __name__ == "__main__":
    r = main()
    print(f"Mode A {r['mode_A_agreement']}/{r['n_questions']}  Mode B {r['mode_B_agreement']}/{r['n_questions']}")
    for row in r["rows"]:
        if not row["mode_A_agrees"] or not row["mode_B_agrees"]:
            print(row["id"], row["intent"], "| known:", row["known_answer"], "| A:", row["mode_A_answer"], "| B:", row["mode_B_answer"])
