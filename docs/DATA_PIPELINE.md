# Data pipeline

> All bundled data is **SYNTHETIC** (fictional person, accounts and merchants).

## 1. Synthetic dataset

`scripts/generate_data.py` (logic in `src/pfa/synthetic.py`) uses `numpy.random.default_rng(20250101)`, so the same seed gives byte-identical output (checked by `tests/test_synthetic_and_db.py`).

| Property | Value |
|---|---|
| Period | 1 Jan 2025 – 30 Jun 2026 (18 full months) |
| Rows | 1,266 (expense 1,050 · transfer 164 · income 39 · refund 13) |
| Accounts | `SAV-001` salary savings (720), `CC-001` credit card (313), `WAL-001` wallet (208), `SAV-002` emergency savings (25) |
| Payment methods | UPI, credit card, wallet, auto-debit (NACH/SI), IMPS, NEFT, debit card, ATM, bank credit/charge |
| Merchants | 53 fictional spending merchants across 13 categories (e.g. "Zappeat", "FreshBasket Mart", "Namma Power Distribution") |

Built-in realism:
- Monthly salary (₹92,400, then ₹1,01,640 from April 2026), a festive bonus, occasional freelance income, and quarterly interest.
- **July 2025 has zero income**: that month's salary is credited on 1 Aug 2025, so August has two salaries.
- Rent (₹22,000, then ₹23,500 from Dec 2025), quarterly society maintenance, seasonal electricity, broadband, mobile, water (bi-monthly), LPG.
- Subscriptions that start (SkyVault Jun 2025, PaperLeaf Feb 2026), stop (IronCore gym after Sep 2025) or are annual (CodeForge).
- A ₹68,499 laptop (Nov 2025), heavier festive months, refunds (full and partial, some crossing month boundaries).
- **Transfers**: monthly SAV-001→SAV-002, wallet top-ups triggered by a simulated wallet balance, a SAV-002→SAV-001 withdrawal, a monthly SIP (one-legged transfer to an investment outside the data), and **credit-card bill payments equal to the previous month's card statement** (both legs present).

**How labels are generated.** `transaction_type` and `category` are assigned by construction: each merchant is declared with one category, and each event (salary, transfer, refund…) is known when it is generated. Descriptions are produced independently from bank-narration templates with noise: alias names, ~12% misspellings (drop, swap, double, vowel drop), ~10% truncation, varied UPI/POS/NACH formats, optional UPI notes (some with weak hints like "milk" or "cab"), and ~6% ambiguous UPI rows with no merchant information at all. Labels therefore do not come from description keywords. However, the same author wrote the generator templates and the type-detection keywords, so type inference on this data (≈100%) is an optimistic estimate.

Files in `data/sample/`:
- `synthetic_transactions.csv`: the dataset (`data_source = SYNTHETIC` on every row)
- `generation_metadata.json`: seed, events, recurring merchants by construction
- `messy_upload_example.csv`: bank-export style file for testing ingestion (dd/mm/yyyy dates, `Withdrawal Amt`/`Deposit Amt`, ₹-formatted strings, 3 duplicates, an invalid date, a missing amount, a blank description)
- `transactions_template.csv`: template for your own data

## 2. CSV template (for your own data)

| Column | Required | Format / notes |
|---|---|---|
| `date` | yes | `YYYY-MM-DD`, `DD/MM/YYYY`, `DD-MM-YYYY`, `DD-Mon-YYYY`… (day-first; one format per file is auto-detected) |
| `description` | yes | Bank narration |
| `amount` | yes* | Signed: **negative = money out of that account**, positive = money in. Accepts `₹1,23,456.50`, `Rs 500`, `(250)`, `1,200 DR`/`CR` |
| `debit` / `credit` | yes* | Alternative to `amount` (aliases: Withdrawal Amt / Deposit Amt …). Only one may be filled per row |
| `account_id` | recommended | Needed to detect transfers between your accounts. Defaults to `ACCOUNT-1` |
| `transaction_id` | optional | If absent, a deterministic hash ID is generated (re-imports are recognised) |
| `merchant` | optional | Extracted heuristically from the description if absent |
| `transaction_type` | optional | `income`, `expense`, `refund`, `transfer`; `debit`/`credit` are treated as unknown and inferred |
| `category` | optional | Any of the app categories (custom names kept with a warning) |
| `payment_method` | optional | Inferred from the description (UPI, ATM, NEFT …) if absent |

\* Either `amount` or `debit`/`credit` columns. Header names are case/space-insensitive, and common bank aliases (`Txn Date`, `Narration`, `Particulars`, `Withdrawal Amt` …) are recognised.

## 3. Ingestion steps (`src/pfa/ingestion.py`)

1. **Safe read**: `.csv` extension only, ≤ 10 MB, ≤ 200,000 rows, binary rejected, UTF-8/CP1252/Latin-1 decoding, all values read as strings; nothing is written to disk except the SQLite DB.
2. **Column validation**: alias mapping, then a file-level error if `date`, `description` or an amount column is missing.
3. **Text cleaning**: control characters removed, whitespace collapsed, max 300 chars.
4. **Date parsing**: the format that parses the most rows wins; unparseable rows are **rejected with a row-numbered error**.
5. **Amount normalisation**: currency symbols, Indian/Western grouping, DR/CR suffixes, parentheses; debit/credit columns combined; missing or non-numeric amounts rejected; rows with both debit and credit filled rejected.
6. **Missing values**: zero-amount rows dropped (warning); blank description → `(no description)`; blank account → `ACCOUNT-1`; blank merchant → extracted; blank payment method → inferred.
7. **Sign sanity**: if a provided type contradicts the sign (e.g. `expense` with a positive amount), the sign is corrected with a warning.
8. **Duplicates**: with IDs, duplicate IDs are removed and same-content rows with different IDs are *flagged, not removed* (they may be genuine repeat purchases). Without IDs, exact duplicates of (date, account, amount, normalised description) are removed.
9. **Transaction type identification** (only where not provided):
   - strong transfer keywords (own a/c, self transfer, wallet top-up/add money, CC bill/card dues, SIP/mutual fund) → `transfer`
   - **pair matching**: equal and opposite amounts in two different accounts within 3 days, where at least one leg has a transfer hint → both legs `transfer` and linked by `transfer_group`
   - refund keywords (refund, reversal, REV-, returned, chargeback) on inflows → `refund`
   - otherwise by sign → `income` / `expense`
   - inflows on card/wallet accounts that match an earlier purchase at the same merchant (≤ 90 days, ≤ purchase amount) → `refund`
10. **Categorisation**: income by income rules (Salary / Interest / Other Income); transfers → Transfer / Credit Card Payment / Investments; spending by the `Categoriser` (ML when p ≥ 0.6, else rules, else `Uncategorised`); refunds inherit the category of the matching purchase.
11. **Report**: rows in/loaded/rejected, duplicates, transfers (and matched pairs), refunds, column mapping, row-level errors and warnings, all shown on the Data Management page before you confirm the import.

## 4. Why transfers are not double-counted

A ₹1,000 card purchase appears as `-1000 expense` on `CC-001`. When the bill is paid, `-X` leaves `SAV-001` and `+X` arrives on `CC-001`; both legs are `transfer` and excluded from spending. Counting the bill payment as spending would count the purchase twice. Likewise, moving money to your own savings or wallet is neither income nor spending. `tests/test_ingestion.py::test_transfer_legs_balance_in_synthetic_data` checks that every matched group sums to zero.

## 5. Storage

`db.save_transactions(mode="replace"|"append")`; append skips IDs already stored. Every import is logged in `import_log`. The DB file (`data/finance.db`, configurable via `PFA_DB_PATH`) is gitignored, created with mode 0600, and can be wiped from the UI.
