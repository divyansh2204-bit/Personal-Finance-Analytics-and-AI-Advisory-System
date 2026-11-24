# Financial metrics and formulas

Implemented in `src/pfa/analytics.py`; each formula is covered by tests in `tests/test_analytics.py` with hand-computable fixtures. A monthly SQL version (`db.monthly_summary_sql`) is checked against the pandas version.

## Conventions

- `amount` is signed per account: negative = money out, positive = money in.
- Month = calendar month of the transaction date (`YYYY-MM`).
- **The analysis range** is every calendar month from the first to the last transaction. Months with no rows are **included with zeros** (they are not silently dropped).
- Relative terms in questions ("last month") refer to the **latest month in the loaded data**, not today's date. Answers always state the month explicitly.
- Transfers (`transaction_type = transfer`: own-account moves, card bill payments, investments/SIP) are excluded from every income and spending metric.

## Definitions

| Metric | Formula |
|---|---|
| Income (month *m*) | `Σ amount` where type = income |
| Gross expenses | `−Σ amount` where type = expense |
| Refunds | `Σ amount` where type = refund (counted in the month the refund is credited) |
| **Expenses / spending** | gross expenses − refunds |
| **Net cash flow** | income − expenses |
| **Savings rate** | `net cash flow / income × 100`; **undefined (shown as n/a) when income ≤ 0** |
| Period savings rate | `(Σ income − Σ expenses) / Σ income × 100` over the period (not the mean of monthly rates) |
| Category spending | `−Σ amount` over expense and refund rows of that category (refunds net against their category) |
| Share of spending | category spending / total spending in the period × 100 |
| Average monthly spending | `Σ spending over months in range / number of months in range` (zero months count) |
| Month-over-month change | `abs = current − previous`; `pct = abs / previous × 100`, **undefined when previous = 0** |
| "Notable" change | `|abs| ≥ ₹1,000` **and** (`|pct| ≥ 25%` or pct undefined). Configurable heuristic, not a financial standard |
| Largest expenses | expense rows sorted by `−amount` (gross, before refunds) |
| Expense trend | least-squares slope of monthly spending vs month index (₹/month), also as % of the mean; needs ≥ 3 months |
| Budget variance | `budget − actual` (positive = under budget) |
| Variance % | `(actual − budget) / budget × 100` |
| Budget used % | `actual / budget × 100`; **over budget** iff `actual > budget` |
| Months over budget | count of months where actual > the **current** budget (budgets are not versioned) |

## Recurring expense detection

For each merchant's expense series:
1. at least 3 payments;
2. gaps between consecutive payments: the median gap must be within ±25% of a nominal period (weekly 7, monthly 30.44, bi-monthly 60.88, quarterly 91.31 days), **and** ≥ 75% of individual gaps must be within that tolerance;
3. amount coefficient of variation (std/mean) ≤ 0.5. **Fixed** if CV ≤ 0.20, otherwise **variable** (e.g. electricity);
4. **active** if the last payment is within 1.5 periods of the data end; next expected date = last + period;
5. monthly equivalent = median amount × 30.44 / period.

On the synthetic data this finds exactly the 15 recurring series that exist by construction, including the stopped gym and language class (test: `test_synthetic_recurring_matches_ground_truth`). Annual payments (only 2 occurrences) are not detected.

## Edge cases handled

| Case | Behaviour |
|---|---|
| Zero-income month (July 2025 in the sample) | savings rate undefined (NaN / "n/a"), net cash flow negative, month listed in "months with no income" |
| Month with no transactions | appears with zeros in tables and averages |
| Previous month spending = 0 | % change undefined, flagged notable on absolute change alone |
| Refund in a later month than the purchase | reduces spending in the refund month (cash basis) |
| Category with spending but no budget | status "no budget" |
| Partial first/last month | flagged on the Overview page if data starts > 3 days late or ends > 3 days early |
| Negative net spending in a category (refunds > purchases that month) | kept as negative; stacked chart clips at 0 for display only |

## Worked example (from `tests/conftest.py::small_df`)

January 2026: salary 50,000; rent 20,000; groceries 3,000; food 1,000; food refund 400; own-account transfer 5,000 (both legs).
- Gross expenses = 24,000; refunds = 400; **expenses = 23,600**
- **Net cash flow = 26,400**; **savings rate = 52.8%**
- Food & Dining spending = 600; the 5,000 transfer contributes to neither side.

February 2026 has no income → savings rate undefined, net cash flow −24,500.
