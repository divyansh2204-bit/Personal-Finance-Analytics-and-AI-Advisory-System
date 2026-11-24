# Interview preparation

Questions an interviewer might ask about this project, with answers grounded in the code. File references point to where each idea is implemented.

## Pandas

**1. How do you compute monthly income and spending without losing months that have no transactions?**
Group by `month`, sum the signed amounts masked by type (`amount.where(type == "income", 0)`), then `reindex` on the full `pd.period_range(min, max, freq="M")` with `fill_value=0` (`analytics.monthly_summary`). Without the reindex, a month with no rows disappears and averages are overstated.

**2. Why `where`/masking instead of filtering then grouping?**
Masking keeps every row in a single groupby, so all measures (income, gross expenses, refunds, transfers) are aligned on the same index in one pass. Filtering separately and joining risks misaligned or missing months.

**3. How is the month-by-category table built?**
`pivot_table(index="month", columns="category", values="spend", aggfunc="sum", fill_value=0)`, then reindexed on all months (`category_by_month`). Refunds enter as negative spend, so the cell is net spending.

**4. How do you make duplicate detection robust to formatting differences?**
Build a key from the ISO date, account, amount formatted to 2 decimals, and a normalised description (lowercase, punctuation collapsed, long digit runs removed), then `duplicated(keep="first")`. With transaction IDs present, IDs are authoritative and same-content rows are only flagged, because two identical ₹500 metro recharges on the same day can be genuine.

**5. How did you avoid `SettingWithCopyWarning` and chained-assignment bugs?**
Explicit `.copy()` after filtering and `.loc[mask, cols] = values` assignments in `ingestion.process`.

## SQL

**6. Why SQLite and SQLAlchemy?**
Single-user, local-first, zero setup, and the file can be permissioned and deleted. SQLAlchemy Core gives a typed schema, parameterised statements (no SQL injection from CSV content), and a portable layer.

**7. Write the SQL for monthly net spending.**
```sql
SELECT month,
       SUM(CASE WHEN transaction_type='income'  THEN amount ELSE 0 END) AS income,
      -SUM(CASE WHEN transaction_type='expense' THEN amount ELSE 0 END)
      -SUM(CASE WHEN transaction_type='refund'  THEN amount ELSE 0 END) AS expenses
FROM transactions GROUP BY month ORDER BY month;
```
`db.monthly_summary_sql` implements this, and a test asserts it matches the pandas result.

**8. How does append-mode import avoid inserting the same rows twice?**
`transaction_id` is the primary key. When a file has no IDs, a deterministic SHA-1 of (date, account, amount, normalised description, occurrence index) is generated, so re-importing the same file yields the same IDs and `save_transactions(mode="append")` skips them.

**9. How would you find recurring merchants in SQL?**
Use `LAG(date) OVER (PARTITION BY merchant ORDER BY date)` to get gaps, then aggregate per merchant: `COUNT(*) >= 3`, median or average gap near 30 days, and `STDDEV(amount)/AVG(amount)` small. The project does this in pandas (`detect_recurring`) because the median and the "75% of gaps within tolerance" rule are simpler there.

## Data cleaning

**10. How do you parse dates when files use different formats?**
Try a list of explicit formats and keep the one that parses the most values (`parse_dates`). Explicit formats avoid pandas silently mixing day-first and month-first in one column. Day-first is preferred for Indian statements, and unparseable rows are rejected with row numbers.

**11. What amount formats do you normalise?**
`₹1,23,456.50`, `Rs. 500`, `INR 99`, `(250.00)` → −250, `1,200 DR` → −1200, `CR` suffix, leading `+`/`-`, and separate debit/credit columns (a row with both filled is rejected as ambiguous). Anything else becomes NaN and the row is reported as an error.

**12. How are transfers between own accounts identified, and why does it matter?**
(a) strong keywords (own a/c, self transfer, add money, CC bill payment, SIP); (b) pair matching: equal and opposite amounts in different accounts within 3 days, where at least one leg has a transfer hint. Both legs are typed `transfer` and linked by a group ID. Without this, paying a ₹30,000 card bill would add ₹30,000 of "spending" on top of the purchases already counted on the card.

**13. How are refunds handled?**
Inflows with refund/reversal keywords, or card/wallet inflows matching an earlier purchase at the same merchant (≤ 90 days, ≤ purchase amount), are typed `refund`. They inherit the purchase's category and reduce that category's spending. They are never counted as income.

**14. What happens with missing values?**
Missing date or amount: row rejected and reported. Missing description, account, merchant or payment method: filled with explicit placeholders or heuristics, with warnings. Zero amounts: dropped with a warning. Nothing is silently imputed into financial totals.

## Classification

**15. Why is the rule-vs-ML comparison not circular here?**
Labels come from the merchant definitions in the generator, not from keywords. Descriptions are generated independently with noise (misspellings, truncation, ambiguous UPI rows). The rule vocabulary excludes generator merchant names. And the primary test split holds out whole merchants.

**16. Your ML model scored 0.95 macro F1 on one split and 0.17 on another. Explain.**
Random and temporal splits contain the same merchants in train and test, so TF-IDF character n-grams effectively memorise merchant names. The merchant-held-out split has only unseen names like "Zappeat", which carry no category signal, so the model fails and rules (0.52) win. The takeaway: ML is useful for a user's recurring merchants once trained on their own labels, but not as a general categoriser.

**17. Why macro F1 instead of accuracy?**
Classes are imbalanced (Food & Dining ≈ 30% of rows, Fees < 1%). Accuracy rewards the big classes; macro F1 weights each category equally. Precision is also reported separately because a wrong category is worse than "Uncategorised".

**18. How did you pick the confidence threshold?**
A sweep over 0–0.9 for both combination strategies (`classifier_report.md`). `ml@0.6` gave temporal macro F1 0.959 with precision 0.997 while leaving ~8% uncategorised, at a small cost on unseen merchants (0.488 vs 0.522 for rules). Logistic regression was preferred over Complement NB because the strategy relies on reasonably calibrated probabilities.

**19. What does the confusion matrix tell you?**
On the merchant-held-out split (seed 0), almost all errors for both the rules and the chosen `ml@0.6` strategy are rows left "Uncategorised" (e.g. 43 Groceries rows), which means high precision and low recall. The confidence gate pushes unseen-merchant ML guesses back to the rules instead of letting them through as wrong labels. The largest genuine misclassification is Groceries → Shopping (8 rows), caused by the rule keyword "store" matching "Annapurna Stores". Files: `evaluation/results/confusion_matrix_*.csv`.

## Financial analytics

**20. Define savings rate and its edge cases.**
`(income − spending) / income × 100`, where transfers to savings and investments count as saved. Undefined when income ≤ 0 (July 2025 in the sample: salary arrived on 1 August), shown as "n/a" rather than 0% or infinity. Period rates use summed income and spending, not the average of monthly rates.

**21. Why count credit-card purchases when charged rather than when the bill is paid?**
Budgeting cares about *when you decided to spend*, and the purchase line carries the merchant and category. The bill payment is a transfer that settles a liability. Counting both would double count.

**22. How do you decide a change is "significant"?**
It is a configurable heuristic (≥ ₹1,000 and ≥ 25%, or the previous month was zero), labelled as such in the UI and answers. Presenting an arbitrary threshold as a financial fact would be misleading.

**23. What are the limitations of budget history?**
Budgets are not versioned, so every past month is compared with the current budget. Versioning would need a `valid_from` column and an as-of join.

## AI grounding

**24. How do you stop the LLM from inventing numbers?**
(1) The LLM never computes: pandas produces a facts JSON. (2) The prompt says to copy figures exactly and calculate nothing. (3) A post-check extracts every number (₹, Indian grouping, %, lakh/crore/k) and requires a match in the facts within rounding tolerance. (4) On failure, the deterministic answer is shown. (5) Projection or hypothetical questions are never sent to the LLM.

**25. What was the measured failure rate, and what does it not tell you?**
Before the scope guard: 3/47 answers (6.4%) failed, all in the adversarial set (3/8). After the guard: 0/42. The guard was designed after seeing those questions, so 0% is optimistic. Also, number-level grounding is not semantic correctness: two answers passed the check while misusing a real figure ("₹59,800 next year").

**26. Why a rule-based intent parser instead of letting the LLM do everything?**
It is deterministic, testable, fast, and works without the LLM. The LLM is used only as a fallback router constrained to a fixed intent list, and it never supplies figures.

**27. What data does the LLM receive, and why does it matter?**
Only the aggregated facts for one question, sent to `localhost` (non-local hosts are refused in code). No raw transactions, descriptions or IDs. This limits exposure even if the model or its logs were compromised.

**28. How would you evaluate answer correctness beyond grounding?**
The benchmark: 29 questions whose known answers come from an independent pandas oracle that does not import the app. Mode A (labels given) tests analytics and routing (29/29). Mode B (labels stripped) tests the whole pipeline (27/29, and the two misses were added deliberately to show the benchmark catches categorisation errors). Known answers are still marked NEEDS HUMAN VERIFICATION.
