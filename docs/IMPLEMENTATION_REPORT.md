# Implementation report

Built against `docs/spec.md` (section 15 overrides sections 1–14). Environment: macOS Apple Silicon, Python 3.12.16 in `.venv`, SQLite only, Ollama `qwen2.5:7b` local.

## 1. Implemented features

| Spec area | Status | Where |
|---|---|---|
| Seeded synthetic INR data, 18 months, 4 accounts, fictional merchants, transfers + CC bill payments, refunds, subscriptions, zero-income month | Done | `src/pfa/synthetic.py`, `scripts/generate_data.py`, `data/sample/` |
| Documented CSV template | Done | `data/sample/transactions_template.csv`, `docs/DATA_PIPELINE.md` §2 |
| CSV upload, column validation, date parsing, amount normalisation, duplicates, missing values, type identification, refunds, transfers, error reporting | Done | `src/pfa/ingestion.py`, Data Management page |
| Transfers not double-counted | Done | type `transfer` excluded from all metrics; pair-matching with group IDs |
| Rule-based categorisation + TF-IDF classifiers + comparison | Done | `src/pfa/categorise.py`, `evaluation/evaluate_classifier.py` |
| Monthly income/expenses, net cash flow, savings rate, category totals, budget variance, recurring, MoM, average, largest, trends | Done | `src/pfa/analytics.py`, `docs/FINANCIAL_METRICS.md` |
| Budgets: define, compare, over-budget, history, stored locally | Done | Budget Tracker page, `budgets` table |
| AI Q&A on verified results, LLM explanation, deterministic fallback, no invented figures | Done | `src/pfa/assistant.py`, `src/pfa/grounding.py` |
| Dashboard: Overview, Transactions, Spending, Budget, Recurring, AI Insights, Data Management | Done | `app.py`, `src/pfa/charts.py` |
| Privacy: local-first, no secrets, safe files, localhost-only LLM, DB handling | Done | see `docs/PRIVACY_AND_LIMITATIONS.md` |
| "Educational tool, not financial advice" + SYNTHETIC labels in UI | Done | every page header, sidebar badge |
| Benchmark of 20+ questions with independent known answers, NEEDS HUMAN VERIFICATION | Done (29) | `evaluation/oracle.py`, `evaluation/benchmark.py`, `evaluation/benchmark_questions.json` |
| Grounding failure-rate measurement | Done | `evaluation/grounding_eval.py`, `evaluation/results/grounding_results*.md` |

Additions beyond the spec: category correction in the Transactions page + retraining on your own labels; a scope guard for projection/hypothetical questions; an LLM intent router restricted to a fixed list; a SQL cross-check of the pandas metrics; formula-injection-safe exports; Streamlit telemetry disabled and server bound to localhost.

## 2. Tested functionality

`.venv/bin/python -m pytest` → **120 passed**.

| Spec test area | Test file / test |
|---|---|
| Income calculations | `test_analytics.py::test_monthly_income` |
| Expense calculations | `test_monthly_expenses_net_of_refunds` |
| Transfer exclusion | `test_transfers_excluded`, `test_ingestion.py::test_transfer_pair_identified_and_linked`, `test_transfer_legs_balance_in_synthetic_data`, `test_unrelated_equal_amounts_not_paired` |
| Refund handling | `test_refund_reduces_category`, `test_refund_identified_and_inherits_category`, `test_refund_by_merchant_match_on_card` |
| Savings rate | `test_net_cash_flow_and_savings_rate`, `test_savings_rate_all_zero_income` |
| Budget variance | `test_budget_variance`, `test_budget_history` |
| Category totals | `test_category_totals` |
| Recurring detection | `test_recurring.py` (monthly fixed, variable, stopped, quarterly, synthetic ground truth) |
| CSV validation | `test_ingestion.py` (amount/date parsing, missing columns, size/binary/extension, messy export, duplicates, missing values, sign correction, control chars) |
| AI answer grounding | `test_grounding.py` (checker, fallback, LLM error, scope guard, aggregated-only facts, self-grounded deterministic answers, localhost-only) |
| Benchmark | `test_benchmark.py` (mode A all agree; oracle does not import the app) |
| Dashboard | `test_app.py` (all 7 pages render with notices; AI page answers a question) |
| Other | assistant intents/periods, categoriser strategies, generator determinism and shape, CC statement = payment, DB round-trip/append/permissions/budgets/corrections |

Evaluation results (all on SYNTHETIC data):
- **Categorisation** (macro F1): rules 0.522 / 0.506 / 0.532; TF-IDF+LogReg 0.165 / 0.943 / 0.953; chosen `ml@0.6` 0.488 / 0.953 / 0.959 on merchant-held-out / random / temporal splits. Precision, recall, per-class metrics and confusion matrices: `evaluation/results/classifier_report.md`.
- **Benchmark**: 29 questions; mode A (labels provided) **29/29** agree with the oracle; mode B (labels stripped, app infers types and categories) **27/29** (Q28/Q29 deliberately target months with categorisation errors). All known answers are marked NEEDS HUMAN VERIFICATION.
- **Grounding** (qwen2.5:7b): before the scope guard, 3/47 LLM answers failed the number check (all 3 among the 8 adversarial questions), plus 2 grounded-but-misleading answers. After the guard: 0/42 (5 questions intercepted). The guard was written after seeing the adversarial set, so this rate is optimistic.
- **Type inference** with labels stripped: 1,266/1,266 rows match the generator's labels (optimistic; same author wrote templates and keywords).

Bugs found during testing and fixed: "cash flow" parsed as the Cash Withdrawal category; the verb "may" parsed as the month May; a cashback credit landing in the intended zero-income month; recurring ground truth initially missing the bi-monthly/quarterly series; regex group warnings; a duplicated section in the classifier report; and an incorrect statement about the confusion matrix in the interview notes.

## 3. Optional local LLM features
Need Ollama running with the configured model (`OLLAMA_MODEL`, default `qwen2.5:7b`):
- LLM phrasing of answers on the AI Insights page (toggle; off automatically if the model is unreachable)
- LLM intent routing for questions the rule parser does not recognise
- `evaluation/grounding_eval.py`

Everything else, including all deterministic answers, works without Ollama (`PFA_USE_LLM=0` forces this).

## 4. Known limitations
See `docs/PRIVACY_AND_LIMITATIONS.md`. The main ones: ML categorisation does not generalise to unseen merchants; all metrics come from synthetic data; grounding checks numbers, not meaning; budgets are not versioned; one date format per file; the assistant supports 14 question types; no authentication (local single-user only).

## 5. Reproduce everything
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/generate_data.py
.venv/bin/python scripts/init_db.py
.venv/bin/python scripts/train_classifier.py
.venv/bin/python -m pytest
.venv/bin/python evaluation/evaluate_classifier.py
.venv/bin/python evaluation/benchmark.py
.venv/bin/python evaluation/grounding_eval.py   # optional, needs Ollama
.venv/bin/streamlit run app.py
```

Screenshots were not captured: that would need screen-recording permissions or browser automation outside this workspace. The UI was verified with Streamlit's AppTest and by booting the server and checking its health endpoint.
