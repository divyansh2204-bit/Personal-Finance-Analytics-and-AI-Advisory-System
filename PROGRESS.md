# PROGRESS — Personal Finance Analytics and AI Advisory System

Spec: `docs/spec.md` (section 15 overrides sections 1–14). Do not modify `docs/spec.md`.

## Phase plan

| # | Phase | Status |
|---|-------|--------|
| 0 | Setup: git, PROGRESS.md, .gitignore, requirements, `.venv` (Python 3.12) | done |
| 1 | Seeded synthetic INR data generator (18 months, 3+ accounts, noisy descriptions) + CSV template | done |
| 2 | Ingestion: validation, parsing, normalisation, duplicates, transfers/refunds/CC bill payments, SQLite store | done |
| 3 | Categorisation: rule baseline + TF-IDF/LogReg, held-out evaluation (unseen merchants) | done |
| 4 | Analytics + budgets (formulas, zero-income handling, recurring detection) | done |
| 5 | AI assistant: intent routing → verified results → Ollama explanation; deterministic fallback; grounding checker | done |
| 6 | Streamlit dashboard (7 pages, synthetic-data + not-financial-advice notices) | done |
| 7 | Tests + 20+ question benchmark (independent pandas oracle, NEEDS HUMAN VERIFICATION) + grounding eval | done |
| 8 | Docs (8 required files) + README | done |
| 9 | Safety check on tracked files, create NEW private GitHub repo, push | done |

## Log
- Phase 0: venv on Python 3.12.16; deps pinned by range in requirements.txt.
- Phase 1: `scripts/generate_data.py` (seed 20250101) -> `data/sample/synthetic_transactions.csv` (1,266 rows, Jan 2025–Jun 2026, 4 accounts), `messy_upload_example.csv`, `transactions_template.csv`, `generation_metadata.json`. Verified identical MD5 across two runs. July 2025 is a deliberate zero-income month (salary credited 1 Aug).
- Phase 2: `src/pfa/ingestion.py` (column aliases, day-first date detection, ₹/DR/CR/parentheses amounts, debit/credit columns, dedupe by ID or content key, keyword + pair-matched transfer detection, refund keywords + merchant matching, sign correction), `src/pfa/db.py` (SQLite via SQLAlchemy, 0600 file perms, budgets, import log, SQL cross-check query), `scripts/init_db.py`. With labels stripped, inferred types match ground truth on 1,266/1,266 rows. That is optimistic because the same author wrote the generator templates and the keywords.
- Phase 3: `evaluation/evaluate_classifier.py` → `evaluation/results/classifier_report.md`. Finding: TF-IDF+LogReg memorises merchants (macro F1 0.165 on unseen merchants vs 0.522 for rules; 0.953 on the chronological split vs 0.532 for rules). Chosen strategy `ml@0.6` (ML first when p>=0.6, rules fallback). `scripts/train_classifier.py [--from-db]` trains the model (gitignored, regenerated).
- Phase 4: `src/pfa/analytics.py`: monthly summary, period totals, category pivots, MoM changes with configurable 'notable' flags, averages, largest expenses, linear trends, recurring detection (weekly/monthly/bi-monthly/quarterly; fixed vs variable amounts), budget variance and history. SQL cross-check (`db.monthly_summary_sql`) agrees with pandas. Recurring detection finds all 15 by-construction recurring merchants, with no extras.
- Phase 5: `src/pfa/assistant.py` (rule intent parser for 14 intents + optional LLM router restricted to the intent list, pandas-computed facts, deterministic text, Ollama explanation, grounding gate with deterministic fallback), `src/pfa/grounding.py`, `src/pfa/llm.py` (refuses non-localhost hosts), `src/pfa/formatting.py` (₹ Indian grouping).
- Phase 6: `app.py` (7 pages via st.navigation; page functions importable for tests), `src/pfa/charts.py` (fixed categorical order, top-7+Other, single axis, status = colour + icon + label). `.streamlit/config.toml` binds to localhost and disables Streamlit telemetry. All pages render without exceptions under streamlit.testing AppTest.
- Phase 7: pytest suite, 120 tests (`tests/`), all passing. Benchmark `evaluation/benchmark.py`: 29 questions; mode A (labels provided) 29/29 agree with `evaluation/oracle.py`; mode B (labels stripped) 27/29 (Q28/Q29 deliberately target known categorisation errors). Grounding eval (qwen2.5:7b): before the scope guard, 3/47 LLM answers failed (all adversarial) and 2 more were grounded but misleading; after adding the projection/hypothetical scope guard, 0/42 failed. The guard was written after seeing those adversarial questions, so 0% is optimistic. Bugs found by the tests and fixed: 'cash flow' parsed as the Cash Withdrawal category; 'may' (verb) parsed as the month.
- Phase 8: README + docs/ARCHITECTURE, DATA_PIPELINE, FINANCIAL_METRICS, AI_SYSTEM, PRIVACY_AND_LIMITATIONS, PROJECT_EXPLANATION, INTERVIEW_PREPARATION (28 questions), IMPLEMENTATION_REPORT. Confusion-matrix claims checked against the CSVs and corrected.
- Phase 9: the spec's `git ls-files | grep` safety check printed nothing; no secrets or personal data tracked. Created NEW private repo https://github.com/divyansh2204-bit/Personal-Finance-Analytics-and-AI-Advisory-System and pushed `main` (no force). A clean clone regenerates identical data and passes all 120 tests.

## Next (optional ideas)
- Versioned budgets (valid_from) for exact historical comparison.
- Broader adversarial set for the grounding evaluation, written independently of the scope-guard patterns.
- Evaluate categorisation and type inference on a real (consented, anonymised) export.
