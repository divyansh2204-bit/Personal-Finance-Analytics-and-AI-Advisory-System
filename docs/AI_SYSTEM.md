# AI system: categorisation and grounded explanations

> Results below are measured on **SYNTHETIC** data and may not generalise to real bank data.

## Part 1: Transaction categorisation

### Approaches
- **Rule baseline** (`configs/category_rules.json`): ordered keyword lists with word-start matching on the normalised description (long digit runs removed). The vocabulary is generic banking/category words ("pharmacy", "electricity", "rent", "fuel", "grocer"…) and deliberately excludes the generator's merchant names, to avoid a circular evaluation.
- **TF-IDF + Logistic Regression**: character n-grams (2–5, `char_wb`) + word 1–2-grams, `class_weight="balanced"`, C = 10. Character n-grams were chosen because bank narrations are misspelled and truncated.
- **TF-IDF + Complement Naive Bayes**: same features, for comparison.
- **Combinations**: `hybrid` (rules first, ML only for Uncategorised) and `ml` (ML first when p ≥ threshold, otherwise rules).

Neither approach sees the clean `merchant` column: features come from the description only.

### Evaluation design (`evaluation/evaluate_classifier.py`)
1,063 spending rows (expense + refund), 13 categories, 53 merchants. Three splits:
1. **Merchant-held-out** (5 seeds): ~30% of each category's merchants appear only in the test set. This simulates meeting new merchants.
2. **Random stratified 70/30** (5 seeds): the same merchants appear in train and test (optimistic).
3. **Temporal**: train on 2025, test on Jan–Jun 2026. This simulates the app's real use: a model trained on *your* labelled history categorises your *future* transactions.

### Results (macro F1, mean over seeds)

| Method | Merchant-held-out | Random | Temporal |
|---|---|---|---|
| Rules | **0.522** | 0.506 | 0.532 |
| TF-IDF + LogReg | 0.165 | 0.943 | 0.953 |
| TF-IDF + ComplementNB | 0.150 | 0.969 | 0.968 |
| Hybrid (rules first, ML p≥0.6) | 0.513 | 0.935 | 0.943 |
| **ML first p≥0.6, rules fallback (chosen)** | 0.488 | 0.953 | **0.959** (precision 0.997) |

Full tables, per-class metrics, the threshold sweep and confusion matrices: `evaluation/results/classifier_report.md`, `confusion_matrix_*.csv`.

### Interpretation (the honest version)
- The ML models **memorise merchant names**. On unseen merchants they are worse than the rules (0.165 vs 0.522), because a name like "Zappeat" carries no category signal and the model has nothing to transfer.
- The rules have high precision (≈0.84–0.94) but leave ~65% of rows uncategorised.
- On the temporal split, ML-first at p ≥ 0.6 gives the best macro F1 with near-perfect precision, leaving ~8% `Uncategorised` for the user to review. A wrong category is worse than an empty one, so precision was favoured over coverage.
- Complement NB scored slightly higher F1 on the temporal and random splits, but its probabilities are poorly calibrated, and the chosen strategy depends on a confidence threshold. Logistic regression was kept.
- **Why scores may not generalise**: the noise model is the author's guess at real narrations; real bank exports have far more merchants, more formats, multilingual text, and category definitions that differ by person. The ML component is only useful after training on the user's own corrected labels ("Retrain categoriser" on the Data Management page; corrections via the Transactions page editor). The model trained on synthetic data will not recognise real merchants.

## Part 2: Natural-language Q&A with grounding

### Pipeline (`src/pfa/assistant.py`)
1. **Parse** the question with deterministic rules into one of 14 intents (category spend, total spending, top increase/decrease, budget check, recurring, cash flow, notable changes, trend, average, largest expenses, savings rate, income, top categories), plus a category and a period ("last month" = latest month in the data, "in March 2026", "last 3 months", "in 2025", "overall"…).
2. If the rules cannot parse it and the local LLM is available, the LLM may **route** it, choosing only from the fixed intent/category lists (JSON output, validated). The LLM never supplies numbers here.
3. **Compute facts** with pandas (`analytics.py`), as a JSON dict with raw values and pre-formatted strings (`₹3,811`).
4. Build a **deterministic answer** from templates. This is always available and is the answer when Ollama is off.
5. **Scope guard**: questions that ask for projections, hypotheticals, annualising, per-day rates or unit conversions ("next year", "if I cut…", "per year", "in lakhs") are answered deterministically with a note and are **not sent to the LLM**.
6. Otherwise, the LLM (`qwen2.5:7b`, temperature 0) receives the system rules, the question, the facts JSON and the verified summary. It is told to copy figures exactly and compute nothing.
7. **Grounding check** (`grounding.py`): every number in the LLM text (₹ amounts with Indian grouping, %, lakh/crore/k multipliers) must match a number in the facts or question within `max(0.51, 0.5%)`. That tolerance allows rounding to whole rupees or one-decimal percentages, but not invented figures.
8. If the check fails, the LLM draft is discarded and the deterministic answer is shown, with a badge. The audit trail (facts JSON, deterministic text, LLM draft, unsupported numbers) is in an expander.

**Privacy**: the LLM sees only the aggregated facts for the question (no raw transaction list, no descriptions, no IDs; tested by `test_llm_receives_only_aggregated_facts`), and only on `localhost`.

### Grounding results (`evaluation/grounding_eval.py`, qwen2.5:7b)

| Stage | LLM answers | Failed number check | Notes |
|---|---|---|---|
| Before scope guard | 47 | 3 (6.4%); all in the 8 adversarial questions (37.5%) | e.g. "per day … ₹1,957", "≈ ₹352,476 per year", "0.50 lakhs" |
| After scope guard | 42 | 0 (0%) | 5 adversarial questions intercepted before reaching the LLM |

Limitations that matter:
- **Number-level grounding is not semantic correctness.** Before the guard, two answers passed the check but were misleading: "you will spend ₹59,800 next year" (June's spending relabelled as a forecast) and "cutting shopping by half saves ₹4,566" (the full amount, not half). The guard now blocks those question types, but similar misuse can still occur for other phrasings.
- The 0% after-guard rate is **optimistic**: the guard patterns were written after seeing the adversarial set (8 questions), and nothing else was tested against.
- Numbers written as words ("three") and qualitative claims ("increased sharply") are not checked.
- Tolerance means "₹3,800" is accepted for a fact of ₹3,810.96.
- The rule parser covers the phrasings in the tests and examples; unusual phrasings fall back to the LLM router (if available) or a help message.

### Tests
`tests/test_grounding.py`: invented number → fallback; grounded answer → used; LLM exception → deterministic; out-of-scope → no LLM call; deterministic answers are self-consistent with their facts for 14 questions; non-local host refused. `tests/test_assistant.py`: intents, periods, answer values against analytics.
