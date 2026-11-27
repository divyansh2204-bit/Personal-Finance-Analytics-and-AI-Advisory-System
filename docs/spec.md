# CLAUDE CODE TASK: BUILD A COMPLETE PERSONAL FINANCE ANALYTICS AND AI ADVISORY SYSTEM

You are an autonomous senior Python engineer, data scientist, financial analytics developer, and applied AI engineer.

Build a complete, interactive, GitHub-ready personal finance analytics application from scratch.

**Project name:** Personal Finance Analytics and AI Advisory System

**Repository folder:** `Personal-Finance-Analytics-and-AI-Advisory-System`

Work inside the current VS Code workspace.

Implement the complete application, data processing, analytical calculations, AI features, visualisations, tests, and documentation.

Do not stop after creating a basic dashboard.

## 1. Objective

Build a personal finance system that helps users analyse transactions, understand spending behaviour, manage budgets, and receive grounded natural-language financial insights.

The system must combine:

- Transaction processing
- Expense categorisation
- Financial analytics
- Budget management
- Trend analysis
- AI explanations
- Interactive visualisations

This is an educational budgeting and analytics application, not a professional investment advisory service.

## 2. Technology stack

Use:

- Python
- Pandas
- NumPy
- SQLite
- SQLAlchemy
- scikit-learn where justified
- Streamlit
- Plotly
- Ollama or another free local LLM
- Pytest

Prefer SQLite for simple local setup.

Avoid paid APIs.

Make AI functionality optional so the main application works even without a local LLM.

## 3. Dataset

Generate a realistic but fully synthetic transaction dataset for development and testing.

Include:

- Transaction ID
- Date
- Description
- Merchant
- Amount
- Transaction type
- Account identifier
- Category
- Payment method, if useful

Create multiple months of observations.

Include realistic variations such as:

- Recurring expenses
- Salary or income deposits
- Transfers
- Refunds
- Subscriptions
- Shopping
- Food expenses
- Transportation
- Utilities
- Education expenses

All data must be synthetic.

Do not include real personal financial information.

## 4. Data ingestion

Support CSV upload.

Implement:

- Column validation
- Date parsing
- Amount normalisation
- Duplicate detection
- Missing-value handling
- Transaction type identification
- Refund handling
- Transfer identification
- Error reporting

Ensure transfers between a user's own accounts are not double-counted as income or expenses.

## 5. Transaction categorisation

Implement a rule-based baseline using merchant descriptions and keywords.

If the synthetic or available labelled dataset supports meaningful supervised learning, add a scikit-learn classifier.

Possible models:

- Logistic regression
- TF-IDF plus classifier
- Naive Bayes

Compare the ML classifier against the rule-based baseline.

Do not use a complex model without evidence that it improves categorisation.

## 6. Financial analytics

Implement verified calculations for:

- Monthly income
- Monthly expenses
- Net cash flow
- Savings rate
- Category-wise spending
- Budget variance
- Recurring expenses
- Month-over-month changes
- Average monthly spending
- Largest expenses
- Expense trends

Handle zero-income months and missing data correctly.

Document all calculation formulas.

## 7. Budget management

Allow users to:

- Define monthly category budgets.
- Compare actual spending against budgets.
- Identify categories exceeding budgets.
- Review historical budget performance.

Store budget settings locally.

Use clear visual indicators without presenting arbitrary thresholds as financial facts.

## 8. AI insights

Implement a natural-language assistant that answers questions using verified analytical results.

Example questions:

- How much did I spend on food last month?
- Which category increased the most?
- Did I exceed my transportation budget?
- What are my recurring expenses?
- Summarise my monthly cash flow.
- Which spending categories changed significantly?

Use Python or SQL to calculate answers.

Pass the verified results to the LLM for explanation.

The LLM must not invent financial figures.

If the local model is unavailable, provide deterministic analytical summaries.

Do not send private transaction data to external services without explicit permission.

## 9. Dashboard

Create a polished Streamlit interface with:

### Overview
Income, expenses, net cash flow, and trends.

### Transactions
Searchable and filterable transaction table.

### Spending analysis
Category distribution and monthly trends.

### Budget tracker
Budget versus actual spending.

### Recurring expenses
Detected recurring transactions.

### AI insights
Natural-language question answering and financial summaries.

### Data management
CSV import, validation results, and sample dataset controls.

## 10. Privacy and security

Implement:

- Local-first storage
- No hard-coded secrets
- Safe file handling
- Clear privacy documentation
- No real banking credentials
- No unnecessary external data transmission
- Basic input validation
- Appropriate handling of database files

Do not implement real bank account connections or payment transactions.

## 11. Evaluation

Create tests for:

- Income calculations
- Expense calculations
- Transfer exclusion
- Refund handling
- Savings rate
- Budget variance
- Category totals
- Recurring expense detection
- CSV validation
- AI answer grounding

If a classification model is used, evaluate:

- Precision
- Recall
- Macro F1
- Confusion matrix

Create a benchmark of at least 20 analytical questions with known answers from the synthetic dataset.

## 12. Repository structure

Create:

- `src/`
- `data/`
- `models/`
- `tests/`
- `evaluation/`
- `configs/`
- `docs/`
- `app.py`
- `README.md`
- Dependency files
- `.gitignore`

## 13. Documentation

Create:

- `docs/ARCHITECTURE.md`
- `docs/DATA_PIPELINE.md`
- `docs/FINANCIAL_METRICS.md`
- `docs/AI_SYSTEM.md`
- `docs/PRIVACY_AND_LIMITATIONS.md`
- `docs/PROJECT_EXPLANATION.md`
- `docs/INTERVIEW_PREPARATION.md`
- `docs/IMPLEMENTATION_REPORT.md`

Include at least 20 interview questions covering Pandas, SQL, data cleaning, classification, financial analytics, and AI grounding.

## 14. Completion criteria

The application must work with the included synthetic dataset without requiring a paid service.

The user should be able to upload transactions, inspect analytics, configure budgets, and receive verified summaries.

Run tests and fix errors.

Provide exact commands to launch the application.

At completion, clearly distinguish implemented features, tested functionality, optional local LLM features, and known limitations.

Begin implementation immediately.

## 15. Environment and data specifics (added by project owner)

This section overrides any conflicting instruction in sections 1–14.

### Environment
- macOS (Apple Silicon, 16 GB RAM). Create the virtual environment in `.venv`
  with Python 3.12 (`python3.12 -m venv .venv`), NOT the system default Python 3.15.
- Use SQLite only. Do NOT connect to, create, or modify anything in PostgreSQL —
  other projects' databases live there.
- Ollama is installed and running (http://localhost:11434). Use `qwen2.5:7b` as the
  default model for AI explanations; make the model name configurable via `.env`.
  The app must work fully without Ollama (deterministic summaries).
- The only network call the app may make is to the local Ollama endpoint.
- The workspace already contains `docs/spec.md`. Do not delete or modify it.

### Synthetic data
- Generate the dataset with a seeded, reproducible script (same seed → same data).
- Indian context: amounts in INR (₹), Indian-style salary, rent, UPI and card
  payments, but use FICTIONAL merchant names (no real brands), so nothing can be
  mistaken for real data.
- About 18 months of data for one fictional user with at least three accounts
  (e.g. salary/savings account, credit card, wallet), so transfers and credit-card
  bill payments must be identified and not double-counted.
- Label the data as synthetic everywhere it is shown (UI, README, docs).
- Also provide a documented CSV template so a user can upload their own data.

### Honesty rules for evaluation
- Categorisation: if the synthetic generator assigns categories using the same
  keywords the rule-based baseline uses, the comparison is circular. Add realistic
  noise (varied, misspelled, and ambiguous descriptions; merchants not seen in
  training) and evaluate on a held-out split. Explain clearly in the docs how
  the labels were generated and why the scores may not generalise to real bank data.
- Benchmark answers: compute each of the 20+ known answers with an independent
  method (e.g. direct pandas on the raw synthetic data) separate from the app's
  analytics code, and check that they agree. Mark them "NEEDS HUMAN VERIFICATION".
- AI grounding: test that every number in an LLM answer appears in the computed
  results passed to it; report how often it fails.
- Show a clear "educational tool, not financial advice" notice in the app.

### Workflow rules
- Initialise git at the start. Commit after each completed phase with a clear
  message. At the end, create a NEW PRIVATE GitHub repo named
  `Personal-Finance-Analytics-and-AI-Advisory-System` with `gh` and push to it.
- NEVER push to, modify, or delete any existing GitHub repository. NEVER use
  `git push --force` or `--force-with-lease`. If the repo name is already taken
  or any push fails, stop, record it in PROGRESS.md, and leave the push to me.
- Before pushing, run `git ls-files | grep -Ei '(^|/)\.env$|\.venv|\.db$|\.sqlite'`
  and push only if it prints nothing. The synthetic CSV and the generator script
  may be committed; database files may not (they are regenerated by a script).
- Maintain `PROGRESS.md`: after each phase, record what is done and what is next,
  so a new session can resume if this one stops.
- Never describe anything you wrote as "hand-written", "manually verified", or
  "human-reviewed".
- Screenshots are optional. If capturing them needs system permissions or
  modifying other apps, skip them and say so in the README.