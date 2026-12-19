# Personal Finance Analytics and AI Advisory System

A budgeting and analytics tool for educational use. It does not provide investment, tax, legal or credit advice.

**Sample data:** The bundled accounts, merchants and transactions are synthetic and contain no real personal financial information.

A local-first Streamlit app that imports bank-style CSV statements, separates real income and spending from transfers between your own accounts, categorises transactions, tracks budgets and recurring payments, and answers plain-English questions. Financial metrics are computed with pandas. An optional local LLM through Ollama explains the results; its draft passes through numeric grounding checks before display. These checks allow rounding and do not guarantee semantic correctness.

## Live demo

**[Open the live app](https://personal-finance-analytics-and-ai-advisory-system.streamlit.app/)** (Streamlit Community Cloud, free tier; the app may take up to a minute to wake if it has been idle).

The online version uses the synthetic sample data and gives each visitor a private in-memory session, so changes and uploads are visible only to that visitor and disappear when the tab is closed. The AI Insights page shows the deterministic answers; optional LLM phrasing runs only in the local version with Ollama. Deployment details are in `DEPLOYMENT.md` on the `streamlit-cloud-demo` branch.

## Features

- **Ingestion**: CSV upload with column aliasing (`Txn Date`, `Narration`, `Withdrawal Amt`…), day-first date detection, `₹1,23,456` / `DR` / `CR` / `(250)` amounts, debit/credit columns, duplicate detection, missing-value handling, row-level error report, preview before import.
- **Transaction types**: income, expense, refund, and transfer, with transfers detected by keywords and by matching equal-and-opposite legs across accounts. Detected credit-card bill payments and own-account transfers are excluded from spending totals to reduce double-counting; detection depends on the available transaction details.
- **Categorisation**: keyword baseline plus a TF-IDF + logistic-regression model. Rules and ML were compared on three splits, and the strategy was chosen from that evidence. Category corrections and retraining on your own data are supported.
- **Analytics**: monthly income/spending, net cash flow, savings rate (undefined for zero-income months), category totals, month-over-month changes, averages, trends, largest expenses, recurring detection, budget variance and history.
- **AI Insights**: 14 question types ("How much did I spend on food last month?", "Did I exceed my transportation budget?"…), a deterministic answer always available, an optional Ollama explanation behind a grounding gate, and an audit trail for every answer.
- **Privacy**: SQLite file with 0600 permissions, localhost-only LLM client, Streamlit telemetry off, no secrets, no bank connections.

## Quick start (macOS, Python 3.12)

```bash
git clone https://github.com/divyansh2204-bit/Personal-Finance-Analytics-and-AI-Advisory-System.git
cd Personal-Finance-Analytics-and-AI-Advisory-System
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/generate_data.py      # SYNTHETIC CSVs (already committed; same seed -> same data)
.venv/bin/python scripts/init_db.py            # builds data/finance.db from the sample + example budgets
.venv/bin/python scripts/train_classifier.py   # optional: trains models/category_classifier.joblib
.venv/bin/streamlit run app.py                 # open http://localhost:8501
```
If the database is empty, the app loads the synthetic sample automatically on first start.

### Optional: local LLM explanations

```bash
ollama pull qwen2.5:7b          # Ollama must be running at http://localhost:11434
cp .env.example .env            # optional: change OLLAMA_MODEL, or PFA_USE_LLM=0 to disable
```
Without Ollama, the AI Insights page gives deterministic summaries and everything else works the same.

## Tests and evaluation

```bash
.venv/bin/python -m pytest                       # 120 tests
.venv/bin/python evaluation/evaluate_classifier.py
.venv/bin/python evaluation/benchmark.py
.venv/bin/python evaluation/grounding_eval.py    # needs Ollama
```

All evaluations below use synthetic data.

| Categorisation method | Unseen merchants: macro F1 | Random split: macro F1 | Chronological split: macro F1 |
|---|---|---|---|
| Rules | 0.52 | 0.51 | 0.53 |
| TF-IDF + logistic regression | 0.17 | 0.94 | 0.95 |
| ML first at confidence ≥ 0.6, with rules fallback | 0.49 | 0.95 | 0.96 |

| Question-answering evaluation | Recorded result |
|---|---|
| 29-question benchmark with labels provided | 29/29 |
| Same benchmark with inferred types and categories | 27/29 |
| Numeric grounding failures before scope guard | 3/47 LLM answers |
| Numeric grounding failures after scope guard | 0/42 LLM answers |

The scope guard intercepted five questions before LLM generation. It was developed using the same adversarial examples, so the post-update result is optimistic and is not evidence of error-free answers on unseen questions. Numeric checks also do not establish that a statement uses a number correctly.

The ML model mostly memorises merchant names: it helps for merchants it has seen and does not help for new ones. Benchmark reference answers have not yet been independently verified. Details: [docs/AI_SYSTEM.md](docs/AI_SYSTEM.md), [evaluation/results/](evaluation/results/).

## Use your own data

Download the template from **Data Management** (or `data/sample/transactions_template.csv`). Required columns: `date`, `description`, and `amount` (negative = money out) or `debit`/`credit`. Recommended: `account_id`, so transfers between your accounts can be matched. The full column spec is in [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md). Uploaded data stays in the local SQLite file and can be deleted from the UI.

## Repository layout

```
app.py            Streamlit dashboard          src/pfa/      core package
configs/          heuristics, rules, budgets   data/sample/  SYNTHETIC data + template
scripts/          generate / init / train      evaluation/   classifier eval, oracle, benchmark, grounding
tests/            pytest suite                 models/       trained model (generated, gitignored)
docs/             documentation
```

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Data pipeline](docs/DATA_PIPELINE.md) · [Financial metrics](docs/FINANCIAL_METRICS.md) · [AI system](docs/AI_SYSTEM.md) · [Privacy & limitations](docs/PRIVACY_AND_LIMITATIONS.md) · [Project explanation](docs/PROJECT_EXPLANATION.md) · [Implementation report](docs/IMPLEMENTATION_REPORT.md)
