# Project explanation

## The problem
Bank statements list hundreds of cryptic lines ("UPI/DR/4123…/ZAPPEAT/okfin/pay", "CC BILL PAY XX4321"). People want simple answers: *How much did I spend on food? Am I over budget? What subscriptions am I paying for? Am I saving anything?* Getting those answers right is harder than it looks:

- Money moved between your own accounts (to savings, to a wallet, paying the credit-card bill) is **neither income nor spending**. Counting it double-counts purchases.
- Refunds should reduce spending, not count as income.
- A month with no salary makes "savings rate" undefined, not 0% or -∞.
- Chatbots invent numbers.

## What this project does
A local, single-user Streamlit app that:
1. **Imports** CSV statements (bank-style headers, rupee formatting, DR/CR, debit/credit columns), validates them, reports errors row by row, and removes duplicates.
2. **Identifies transaction types**: income, expense, refund, and transfers between your own accounts (by keywords and by matching equal-and-opposite legs across accounts).
3. **Categorises** spending with a keyword baseline plus a TF-IDF classifier. The combination was chosen from an evaluation that exposes where ML fails.
4. **Computes** documented metrics: income, spending, net cash flow, savings rate, category totals, month-over-month changes, averages, trends, largest expenses, recurring payments, budget variance.
5. **Answers questions** in plain English. The numbers always come from pandas. A local LLM (Ollama, optional) only rewords them, and its answer is shown only if every number in it appears in the computed facts.
6. Ships with an **18-month synthetic INR dataset** for a fictional user with four accounts, so everything works out of the box and nothing real is exposed.

## Who it is for
Learners and reviewers interested in data cleaning, financial analytics and responsible LLM use. It is an **educational tool, not financial advice**.

## How to use it
1. `streamlit run app.py`. The synthetic sample loads automatically on first run.
2. **Overview**: KPIs for a selected month and monthly charts.
3. **Transactions**: filter, search, correct categories, export.
4. **Spending Analysis**: category shares, stacked monthly view, trends, notable changes, largest expenses.
5. **Budget Tracker**: set budgets, see over/within per month and history.
6. **Recurring Expenses**: detected subscriptions and bills, active vs stopped.
7. **AI Insights**: ask questions; inspect the facts behind each answer.
8. **Data Management**: upload your CSV (preview and validation report before import), reset to the sample, retrain the categoriser, delete data.

## What makes it trustworthy (and where it isn't)
- Every formula is documented (FINANCIAL_METRICS.md) and tested with hand-computable fixtures.
- A 29-question benchmark compares app answers with a separate pandas program (`evaluation/oracle.py`) that does not import the app's code: 29/29 agree with labels provided, and 27/29 when the app must infer types and categories itself.
- LLM answers are gated by a grounding check; failure rates are measured and published.
- Known weak points are documented rather than hidden: ML categorisation fails on unseen merchants, number checks do not verify meaning, and all scores come from synthetic data (see PRIVACY_AND_LIMITATIONS.md).

## Project layout
```
app.py                  Streamlit dashboard (7 pages)
src/pfa/                package: ingestion, categorise, analytics, assistant, grounding, llm, db, charts, synthetic
configs/                settings.toml (heuristics), category_rules.json, default_budgets.json
data/sample/            SYNTHETIC dataset, messy example, CSV template, metadata
scripts/                generate_data.py, init_db.py, train_classifier.py
evaluation/             classifier evaluation, oracle + benchmark, grounding evaluation, results/
tests/                  pytest suite (120 tests)
models/                 trained categoriser (generated, gitignored)
docs/                   this documentation
```
