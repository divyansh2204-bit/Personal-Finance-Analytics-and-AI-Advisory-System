# Architecture

> Educational tool, not financial advice. The bundled dataset is **SYNTHETIC**.

## Overview

```
                 ┌──────────────────────────── Streamlit UI (app.py) ────────────────────────────┐
                 │ Overview · Transactions · Spending · Budget · Recurring · AI Insights · Data  │
                 └───────┬──────────────────────────┬──────────────────────────────┬─────────────┘
                         │ read/write               │ questions                    │ CSV upload
                         ▼                          ▼                              ▼
  ┌──────────────┐  ┌──────────────┐   ┌─────────────────────┐        ┌──────────────────────┐
  │ SQLite (db)  │◄─┤ analytics.py │◄──┤ assistant.py        │        │ ingestion.py         │
  │ transactions │  │ pandas       │   │ intent parser       │        │ validate · parse ·   │
  │ budgets      │  │ formulas     │   │ → facts (pandas)    │        │ dedupe · types ·     │
  │ import_log   │  └──────────────┘   │ → deterministic text│        │ transfers · refunds  │
  └──────▲───────┘                     │ → [local LLM] ──────┼──┐     └─────────┬────────────┘
         │                             │ → grounding check   │  │               │ categorise
         │                             └─────────────────────┘  │     ┌─────────▼────────────┐
         │                                                      │     │ categorise.py        │
         └──────────────────── save_transactions ◄──────────────┼─────┤ rules + TF-IDF/LogReg│
                                                                │     └──────────────────────┘
                                         http://localhost:11434 ▼  (only network call; optional)
                                                       ┌──────────────────┐
                                                       │ Ollama qwen2.5:7b│
                                                       └──────────────────┘
```

## Modules (`src/pfa/`)

| Module | Responsibility |
|---|---|
| `config.py` | Paths, category lists, `configs/*.toml|json` loading, `.env` values (Ollama host/model, DB path) |
| `synthetic.py` | Seeded generator of the fictional INR dataset, messy example file, CSV template |
| `ingestion.py` | Safe CSV reading, column aliasing, date/amount parsing, missing values, duplicates, type identification (income / expense / refund / transfer), categorisation, error report |
| `categorise.py` | Rule baseline (`configs/category_rules.json`), TF-IDF + logistic regression pipeline, `Categoriser` strategies, training helper |
| `db.py` | SQLAlchemy Core schema on SQLite, save/append/load, budgets, import log, category corrections, SQL cross-check query |
| `analytics.py` | All financial metrics (see FINANCIAL_METRICS.md), recurring detection, budget variance/history |
| `assistant.py` | Question → intent + slots → facts → deterministic answer → optional LLM explanation → grounding gate; scope guard |
| `grounding.py` | Number extraction (₹, Indian grouping, %, lakh/crore/k) and the "every number must be in the facts" check |
| `llm.py` | Minimal Ollama client, refuses non-localhost hosts |
| `charts.py` | Plotly figure builders (fixed colour order, single axis) |
| `formatting.py` | `₹1,23,456` formatting |

## Key design decisions

1. **Deterministic core, optional AI.** Every number is computed by pandas. The LLM only rewords facts, and its output is shown only if it passes the grounding check. With Ollama off, the app is fully functional.
2. **Local-first.** SQLite file with 0600 permissions; Streamlit bound to `localhost` with telemetry disabled (`.streamlit/config.toml`); the LLM client refuses any host other than localhost.
3. **Transfers are first-class.** Own-account transfers, card bill payments and SIP/investment debits are typed `transfer` and excluded from income and spending, which prevents double counting (a card purchase is counted once, when charged, not again when the bill is paid).
4. **Evidence-driven ML.** The classifier strategy (`ml@0.6`) was chosen from a three-split evaluation (`evaluation/results/classifier_report.md`), and the app falls back to rules if no model is trained.
5. **Configurable heuristics.** Notable-change thresholds, recurring tolerances and budget warning bands live in `configs/settings.toml` and are labelled as heuristics in the UI.
6. **Testable UI.** Page functions in `app.py` are importable; `main()` runs only under `streamlit run`, so `tests/test_app.py` renders each page with Streamlit's AppTest.

## Data model (SQLite)

`transactions(transaction_id PK, date, month, description, merchant, amount, transaction_type, account_id, category, payment_method, data_source, type_source, category_source, transfer_group)`

`budgets(category PK, monthly_budget, updated_at)` · `import_log(id, imported_at, filename, rows_in, rows_loaded, rows_rejected, duplicates_removed, mode)`

`type_source` / `category_source` record *how* each label was obtained (`provided`, `keyword`, `pair_match`, `refund_match`, `sign`, `rule`, `ml`, `type_rule`, `refund_original`, `user`), which makes each label auditable.

## Scripts

| Command | Purpose |
|---|---|
| `scripts/generate_data.py` | Regenerate the synthetic CSVs (same seed → same bytes) |
| `scripts/init_db.py` | Rebuild `data/finance.db` from the sample and set example budgets |
| `scripts/train_classifier.py [--from-db]` | Train the categoriser (sample or your own labelled DB rows) |
| `evaluation/evaluate_classifier.py` | Rules vs ML on three splits |
| `evaluation/benchmark.py` | 29-question benchmark against the independent oracle |
| `evaluation/grounding_eval.py` | LLM grounding failure rate (needs Ollama) |
