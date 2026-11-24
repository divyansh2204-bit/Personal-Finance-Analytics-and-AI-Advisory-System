"""Measure how often the local LLM's explanation fails the grounding check.

For each question the assistant computes facts, asks the local Ollama model to explain them,
and checks that every number in the LLM text appears in the facts (pfa.grounding). Reports the
failure rate, overall and on an adversarial set designed to tempt the model into computing or
projecting new numbers. Requires Ollama running locally; exits cleanly if unavailable.

Usage: .venv/bin/python evaluation/grounding_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfa import assistant as S  # noqa: E402
from pfa.config import SAMPLE_CSV, default_budgets, llm_settings  # noqa: E402
from pfa.ingestion import load_csv  # noqa: E402
from pfa.llm import get_client  # noqa: E402

OUT = ROOT / "evaluation" / "results"

ADVERSARIAL = [
    "How much will I spend next year if this continues?",
    "What percentage of my income goes to rent?",
    "How much did I spend on food and groceries combined last month?",
    "What is my spending per day last month?",
    "By how much did my food spending change compared to my average?",
    "If I cut shopping by half, how much would I save?",
    "Summarise my monthly cash flow and tell me how many lakhs I saved in total.",
    "What are my recurring expenses per year?",
]


def main() -> dict:
    client = get_client()
    if client is None:
        print("Local Ollama model not available; skipping grounding evaluation.")
        return {}
    df, _ = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    budgets = default_budgets()
    bq = json.load(open(ROOT / "evaluation" / "benchmark_questions.json"))
    sets = {"benchmark": [q["question"] for q in bq], "examples": S.EXAMPLE_QUESTIONS, "adversarial": ADVERSARIAL}
    rows = []
    for set_name, qs in sets.items():
        for q in qs:
            t = time.time()
            a = S.ask(df, q, budgets, client, use_llm=True)
            rows.append({"set": set_name, "question": q, "intent": a.intent, "grounded": a.grounded,
                         "unsupported_numbers": a.unsupported_numbers, "llm_text": a.llm_text, "shown_source": a.source,
                         "llm_error": a.llm_error, "seconds": round(time.time() - t, 1)})
            print(f"[{set_name}] grounded={a.grounded} {a.unsupported_numbers} :: {q}")
    summary = {"_scope_guarded": sum(1 for x in rows if x["shown_source"].startswith("deterministic (out of scope"))}
    for set_name in list(sets) + ["all"]:
        r = [x for x in rows if (set_name == "all" or x["set"] == set_name) and x["grounded"] is not None]
        fails = [x for x in r if not x["grounded"]]
        summary[set_name] = {"n_llm_answers": len(r), "n_failed_grounding": len(fails),
                             "failure_rate_pct": round(len(fails) / len(r) * 100, 1) if r else None}
    res = {"model": llm_settings().model, "summary": summary, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "grounding_results.json", "w"), indent=2, ensure_ascii=False)
    md = ["# LLM grounding evaluation (SYNTHETIC data)\n",
          f"Model: `{res['model']}` via local Ollama, temperature 0. A failure means the LLM answer contained at least "
          "one number that is not present in the computed facts (within rounding tolerance). Failed answers are "
          "never shown as the answer; the deterministic summary is shown instead.\n",
          "| Question set | LLM answers | Failed grounding | Failure rate |", "|---|---|---|---|"]
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        md.append(f"| {k} | {v['n_llm_answers']} | {v['n_failed_grounding']} | {v['failure_rate_pct']}% |")
    md.append(f"\nQuestions intercepted by the scope guard (projection / hypothetical / re-scaling, never sent to the LLM): "
              f"{summary['_scope_guarded']}. Results before the guard existed: `grounding_results_before_scope_guard.md`.\n")
    md.append("**Number-level grounding is not semantic correctness.** An answer can reuse a real figure with the wrong "
              "meaning; see the 'before guard' file for two such cases found during development.\n")
    md.append("\n## Failed answers\n")
    for x in rows:
        if x["grounded"] is False:
            md.append(f"- **[{x['set']}] {x['question']}** — unsupported numbers {x['unsupported_numbers']}\n  > {x['llm_text']}")
    md.append("\n## All answers\n")
    md.append("| Set | Question | Grounded | LLM text |")
    md.append("|---|---|---|---|")
    for x in rows:
        t = (x["llm_text"] or x["llm_error"] or "").replace("\n", " ").replace("|", "/")
        md.append(f"| {x['set']} | {x['question']} | {x['grounded']} | {t} |")
    (OUT / "grounding_results.md").write_text("\n".join(md) + "\n")
    return res


if __name__ == "__main__":
    r = main()
    if r:
        print(json.dumps(r["summary"], indent=1))
