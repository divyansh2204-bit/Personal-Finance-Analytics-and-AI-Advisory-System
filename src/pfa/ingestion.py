"""CSV ingestion: safe reading, column mapping, validation, parsing, normalisation,
duplicate detection, transaction-type identification (income / expense / refund /
transfer), and categorisation.

Canonical sign convention: amount < 0 money out of the account, amount > 0 money in.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .categorise import Categoriser, income_category, normalise_text, transfer_category
from .config import ALL_CATEGORIES, TRANSACTION_TYPES, UNCATEGORISED, settings

CANONICAL_COLUMNS = [
    "transaction_id", "date", "description", "merchant", "amount", "transaction_type",
    "account_id", "category", "payment_method",
]
OUTPUT_COLUMNS = CANONICAL_COLUMNS + [
    "data_source", "type_source", "category_source", "transfer_group", "month",
]

COLUMN_ALIASES = {
    "transaction_id": ["transaction_id", "txn_id", "id", "transaction_ref", "reference", "ref_no", "chq_ref_no"],
    "date": ["date", "txn_date", "transaction_date", "value_date", "posting_date", "tran_date"],
    "description": ["description", "narration", "details", "particulars", "remarks", "transaction_details"],
    "merchant": ["merchant", "payee", "merchant_name", "counterparty"],
    "amount": ["amount", "amount_inr", "txn_amount", "transaction_amount", "amt"],
    "debit": ["debit", "withdrawal", "withdrawal_amt", "withdrawal_amount", "debit_amount", "dr_amount", "dr"],
    "credit": ["credit", "deposit", "deposit_amt", "deposit_amount", "credit_amount", "cr_amount", "cr"],
    "dr_cr": ["dr_cr", "debit_credit", "cr_dr", "drcr", "type_dr_cr"],
    "transaction_type": ["transaction_type", "type", "txn_type"],
    "account_id": ["account_id", "account", "account_no", "account_number", "acct", "account_name"],
    "category": ["category", "expense_category"],
    "payment_method": ["payment_method", "mode", "payment_mode", "channel"],
    "data_source": ["data_source"],
}

DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y", "%d-%b-%Y", "%d %b %Y",
                "%d-%b-%y", "%d %b %y", "%Y/%m/%d", "%d.%m.%Y"]

TRANSFER_STRONG = re.compile(
    r"(?:own a/?c|own ac|own account|self transfer|trf (?:to|from) own|wallet top.?up|add(?:ed)? money|wallet load|"
    r"cc bill|credit card payment|card dues|\bsip\b|mutual fund|\bmf sip\b|money added)", re.I)
TRANSFER_WEAK = re.compile(r"(?:transfer|\btrf\b|\bself\b|top.?up|wallet|payment received|bill pay|cc payment)", re.I)
REFUND_KW = re.compile(r"(?:refund|reversal|\brev[- ]|returned|chargeback)", re.I)
CARD_OR_WALLET = re.compile(r"(?:cc|card|credit|wal|wallet)", re.I)
FORMULA_PREFIX = ("=", "+", "-", "@")


class IngestionError(Exception):
    """Raised for file-level problems (size, encoding, missing required columns)."""


@dataclass
class IngestionReport:
    filename: str = ""
    rows_in: int = 0
    rows_loaded: int = 0
    rows_rejected: int = 0
    duplicates_removed: int = 0
    possible_duplicates_flagged: int = 0
    zero_amount_dropped: int = 0
    transfers_detected: int = 0
    transfer_pairs_matched: int = 0
    refunds_detected: int = 0
    column_mapping: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)     # row-level, rows rejected
    warnings: list = field(default_factory=list)   # non-fatal

    def add_error(self, row, column, message):
        self.errors.append({"row": row, "column": column, "message": message})

    def summary(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("errors", "warnings")}


# ---------------------------------------------------------------- reading
def read_csv_safely(source, filename: str = "upload.csv") -> pd.DataFrame:
    """Read an uploaded CSV with size/row limits. `source` is bytes, a path, or a file-like."""
    cfg = settings()["ingestion"]
    if not str(filename).lower().endswith(".csv"):
        raise IngestionError("Only .csv files are accepted.")
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif hasattr(source, "read"):
        raw = source.read()
    else:
        with open(source, "rb") as fh:
            raw = fh.read(int(cfg["max_upload_mb"] * 1024 * 1024) + 1)
    if len(raw) > cfg["max_upload_mb"] * 1024 * 1024:
        raise IngestionError(f"File exceeds the {cfg['max_upload_mb']} MB limit.")
    if b"\x00" in raw[:4096]:
        raise IngestionError("File looks binary, not a text CSV.")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True,
                         nrows=cfg["max_rows"] + 1)
    except Exception as exc:  # pandas ParserError etc.
        raise IngestionError(f"Could not parse CSV: {exc}") from exc
    if len(df) > cfg["max_rows"]:
        raise IngestionError(f"File has more than {cfg['max_rows']} rows.")
    return df


def _norm_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(h).strip().lower()).strip("_")


def map_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    norm = {c: _norm_header(c) for c in df.columns}
    mapping: dict[str, str] = {}
    for canon, aliases in COLUMN_ALIASES.items():
        for orig, n in norm.items():
            if n in aliases and orig not in mapping.values():
                mapping[canon] = orig
                break
    out = pd.DataFrame({canon: df[orig] for canon, orig in mapping.items()})
    return out, mapping


# ---------------------------------------------------------------- parsing helpers
def parse_amount(value) -> float:
    """Parse '₹1,23,456.50', 'Rs. 500', '(250.00)', '1,200 DR', '-45' -> float (NaN if unparseable)."""
    if value is None:
        return np.nan
    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-", "na", "n/a"}:
        return np.nan
    neg = False
    up = s.upper()
    if up.endswith("DR"):
        neg, s = True, s[:-2]
    elif up.endswith("CR"):
        s = s[:-2]
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1]
    s = re.sub(r"(₹|rs\.?|inr)", "", s, flags=re.I).replace(",", "").replace(" ", "")
    if s.startswith("-"):
        neg, s = (not neg), s[1:]
    elif s.startswith("+"):
        s = s[1:]
    if not re.fullmatch(r"\d+(\.\d+)?|\.\d+", s):
        return np.nan
    v = float(s)
    return -v if neg else v


def parse_dates(series: pd.Series) -> tuple[pd.Series, str | None]:
    """Pick the single format that parses the most non-empty values (day-first conventions preferred)."""
    s = series.fillna("").astype(str).str.strip()
    best, best_fmt, best_n = None, None, -1
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        n = int(parsed.notna().sum())
        if n > best_n:
            best, best_fmt, best_n = parsed, fmt, n
    if best_n <= 0:
        parsed = pd.to_datetime(s, errors="coerce", dayfirst=True)
        return parsed, None
    return best, best_fmt


_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(series: pd.Series, max_len: int) -> pd.Series:
    s = series.fillna("").astype(str).map(lambda x: _CTRL.sub(" ", x)).str.strip().str.slice(0, max_len)
    return s.str.replace(r"\s+", " ", regex=True)


def extract_merchant(description: str) -> str:
    """Heuristic merchant name from a bank narration (used only when no merchant column)."""
    d = str(description or "")
    parts = re.split(r"[/\-*]", d)
    parts = [p.strip() for p in parts if p.strip()]
    skip = {"upi", "dr", "cr", "pos", "pcd", "imps", "neft", "p2a", "ach d", "ach", "nach dr", "ecom pur", "si"}
    cands = [p for p in parts if p.lower() not in skip and not re.fullmatch(r"[\dx]+", p.lower())
             and "@" not in p and len(re.sub(r"[^A-Za-z]", "", p)) >= 3]
    name = cands[0] if cands else d
    name = re.sub(r"\b[\dXx]*\d[\dXx]*\b", "", name) if re.search(r"[A-Za-z]{3}", name) else name
    name = re.sub(r"^(POS|ECOM PUR|NACH DR|SI|ACH D|Paid to|Payment to)\s+", "", name, flags=re.I)
    name = re.sub(r"\s+(BENGALURU KA|BENGALURU|BANGALORE|BLR)(\s+IN)?$", "", name, flags=re.I)
    return " ".join(name.split()).strip().title()[:60] or "Unknown"


def infer_payment_method(description: str) -> str:
    d = str(description or "").upper()
    for pat, name in [(r"\bUPI", "UPI"), (r"\b(ATM|NWD)\b", "ATM"), (r"\b(POS|PCD)\b", "Debit Card"),
                      (r"\b(NACH|ACH|SI)\b", "Auto-debit"), (r"\bIMPS", "IMPS"), (r"\bNEFT", "NEFT"),
                      (r"WALLET", "Wallet")]:
        if re.search(pat, d):
            return name
    return "Unknown"


def _make_id(row_key: str) -> str:
    return "GEN-" + hashlib.sha1(row_key.encode("utf-8")).hexdigest()[:16]


def defuse_formula(s: str) -> str:
    """Prevent CSV/spreadsheet formula injection when data is later exported."""
    return "'" + s if isinstance(s, str) and s.startswith(FORMULA_PREFIX) and not re.fullmatch(r"[-+]?[\d.,]+", s) else s


# ---------------------------------------------------------------- type identification
def identify_types(df: pd.DataFrame, report: IngestionReport) -> pd.DataFrame:
    """Fill transaction_type where not supplied, detect transfers between own accounts and refunds."""
    cfg = settings()["ingestion"]
    df = df.copy()
    df["transfer_group"] = ""
    unknown = df["transaction_type"] == ""
    desc = df["description"]

    # 1) strong transfer keywords
    strong = unknown & desc.str.contains(TRANSFER_STRONG)
    df.loc[strong, ["transaction_type", "type_source"]] = ["transfer", "keyword"]

    # 2) matched pairs across own accounts: equal and opposite amounts within N days,
    #    at least one leg with a transfer hint. Also links legs already labelled as transfers.
    window = pd.to_timedelta(int(cfg["transfer_match_window_days"]), unit="D")
    cand = df[(df["transaction_type"].isin(["", "transfer"]))].copy()
    cand["abs_amt"] = cand["amount"].abs().round(2)
    cand["hint"] = cand["description"].str.contains(TRANSFER_WEAK) | cand["description"].str.contains(TRANSFER_STRONG) \
        | (cand["transaction_type"] == "transfer")
    used: set = set()
    gid = 0
    outs = cand[cand["amount"] < 0].sort_values("date")
    ins = cand[cand["amount"] > 0]
    ins_by_amt = {a: g.sort_values("date") for a, g in ins.groupby("abs_amt")}
    for idx, o in outs.iterrows():
        pool = ins_by_amt.get(o["abs_amt"])
        if pool is None:
            continue
        for jdx, i in pool.iterrows():
            if jdx in used or i["account_id"] == o["account_id"]:
                continue
            if abs(i["date"] - o["date"]) > window:
                continue
            if not (o["hint"] or i["hint"]):
                continue
            gid += 1
            g = f"TG-{gid:05d}"
            for k in (idx, jdx):
                if df.at[k, "transaction_type"] == "":
                    df.at[k, "transaction_type"] = "transfer"
                    df.at[k, "type_source"] = "pair_match"
                df.at[k, "transfer_group"] = g
            used.add(jdx)
            report.transfer_pairs_matched += 1
            break

    # 3) refunds: refund keywords on inflows, or inflow on card/wallet matching an earlier purchase
    unknown = df["transaction_type"] == ""
    kw_ref = unknown & (df["amount"] > 0) & desc.str.contains(REFUND_KW)
    df.loc[kw_ref, ["transaction_type", "type_source"]] = ["refund", "keyword"]

    # 4) everything else by sign
    unknown = df["transaction_type"] == ""
    df.loc[unknown & (df["amount"] > 0), ["transaction_type", "type_source"]] = ["income", "sign"]
    df.loc[unknown & (df["amount"] < 0), ["transaction_type", "type_source"]] = ["expense", "sign"]

    # 5) income on a card/wallet account that matches an earlier purchase at same merchant -> refund
    rwin = pd.to_timedelta(int(cfg["refund_match_window_days"]), unit="D")
    exp = df[df["transaction_type"] == "expense"]
    for idx, r in df[(df["transaction_type"] == "income") & (df["type_source"] == "sign")].iterrows():
        if not CARD_OR_WALLET.search(str(r["account_id"])):
            continue
        prior = exp[(exp["merchant"] == r["merchant"]) & (exp["account_id"] == r["account_id"])
                    & (exp["date"] <= r["date"]) & (exp["date"] >= r["date"] - rwin) & (exp["amount"].abs() >= r["amount"])]
        if len(prior) and r["merchant"] not in ("", "Unknown"):
            df.at[idx, "transaction_type"] = "refund"
            df.at[idx, "type_source"] = "refund_match"

    report.transfers_detected = int((df["transaction_type"] == "transfer").sum())
    report.refunds_detected = int((df["transaction_type"] == "refund").sum())
    unmatched = df[(df["transaction_type"] == "transfer") & (df["transfer_group"] == "")]
    if len(unmatched):
        report.warnings.append(
            f"{len(unmatched)} transfer rows have no matching opposite leg in the uploaded accounts "
            "(e.g. investments, or the other account is not in the file). They are excluded from income and expenses.")
    return df


# ---------------------------------------------------------------- main entry point
def process(raw: pd.DataFrame, filename: str = "upload.csv", categoriser: Categoriser | None = None,
            default_account: str = "ACCOUNT-1") -> tuple[pd.DataFrame, IngestionReport]:
    """Validate and normalise a raw CSV DataFrame (all-string columns) into canonical form."""
    cfg = settings()["ingestion"]
    report = IngestionReport(filename=filename, rows_in=int(len(raw)))
    df, mapping = map_columns(raw)
    report.column_mapping = mapping

    missing = [c for c in ("date", "description") if c not in df.columns]
    has_amount = "amount" in df.columns or ("debit" in df.columns or "credit" in df.columns)
    if not has_amount:
        missing.append("amount (or debit/credit columns)")
    if missing:
        raise IngestionError(f"Missing required column(s): {', '.join(missing)}. Found: {list(raw.columns)}")

    n = len(df)
    df.index = pd.RangeIndex(n)
    row_no = pd.Series(np.arange(n) + 2, index=df.index)  # +2 = header line + 1-based
    for c in COLUMN_ALIASES:
        if c not in df.columns:
            df[c] = ""
    for c in ["description", "merchant", "account_id", "category", "payment_method", "transaction_type",
              "transaction_id", "data_source"]:
        df[c] = clean_text(df[c], cfg["max_text_length"])
    reject = pd.Series(False, index=df.index)

    # --- dates
    dates, fmt = parse_dates(df["date"])
    if fmt:
        report.warnings.append(f"Dates parsed with format {fmt}.")
    bad = dates.isna()
    for i in df.index[bad]:
        report.add_error(int(row_no[i]), "date", f"Unparseable or missing date: '{df.at[i, 'date']}'")
    reject |= bad
    df["date"] = dates

    # --- amounts
    if mapping.get("amount"):
        amt = df["amount"].map(parse_amount)
        if mapping.get("dr_cr"):
            flag = df["dr_cr"].str.upper().str.strip()
            amt = np.where(flag.str.startswith("D"), -amt.abs(), np.where(flag.str.startswith("C"), amt.abs(), amt))
            amt = pd.Series(amt, index=df.index)
    else:
        deb = df["debit"].map(parse_amount)
        cre = df["credit"].map(parse_amount)
        both = deb.notna() & cre.notna() & (deb != 0) & (cre != 0)
        for i in df.index[both]:
            report.add_error(int(row_no[i]), "amount", "Both debit and credit are filled; ambiguous.")
        reject |= both
        amt = cre.fillna(0) - deb.abs().fillna(0)
        amt[deb.isna() & cre.isna()] = np.nan
    bad = amt.isna() & ~reject
    for i in df.index[bad]:
        report.add_error(int(row_no[i]), "amount", "Missing or non-numeric amount.")
    reject |= amt.isna()
    df["amount"] = amt.astype(float).round(2)

    # --- reject rows
    df = df[~reject].copy()
    report.rows_rejected = int(reject.sum())

    zero = df["amount"] == 0
    if zero.any():
        report.zero_amount_dropped = int(zero.sum())
        report.warnings.append(f"{int(zero.sum())} zero-amount rows dropped.")
        df = df[~zero]

    # --- missing-value handling for optional fields
    blank_desc = df["description"] == ""
    if blank_desc.any():
        report.warnings.append(f"{int(blank_desc.sum())} rows had no description; set to '(no description)'.")
        df.loc[blank_desc, "description"] = "(no description)"
    blank_acct = df["account_id"] == ""
    if blank_acct.any():
        report.warnings.append(f"{int(blank_acct.sum())} rows had no account; assigned '{default_account}'.")
        df.loc[blank_acct, "account_id"] = default_account
    blank_m = df["merchant"] == ""
    df.loc[blank_m, "merchant"] = df.loc[blank_m, "description"].map(extract_merchant)
    blank_pm = df["payment_method"] == ""
    df.loc[blank_pm, "payment_method"] = df.loc[blank_pm, "description"].map(infer_payment_method)
    df["data_source"] = df["data_source"].where(df["data_source"] != "", "UPLOAD")

    # --- transaction type normalisation (provided values)
    t = df["transaction_type"].str.lower().str.strip()
    t = t.replace({"debit": "", "credit": "", "dr": "", "cr": "", "withdrawal": "", "deposit": ""})
    invalid = (t != "") & ~t.isin(TRANSACTION_TYPES)
    if invalid.any():
        report.warnings.append(f"{int(invalid.sum())} rows had unknown transaction_type values; inferred instead.")
        t[invalid] = ""
    df["transaction_type"] = t
    df["type_source"] = np.where(t != "", "provided", "")
    # sign sanity for provided types (handles files that store all amounts as positive numbers)
    flip_exp = (t == "expense") & (df["amount"] > 0)
    flip_inc = (t.isin(["income", "refund"])) & (df["amount"] < 0)
    if flip_exp.any() or flip_inc.any():
        report.warnings.append(
            f"{int(flip_exp.sum() + flip_inc.sum())} amounts had a sign inconsistent with their type; sign corrected.")
        df.loc[flip_exp, "amount"] = -df.loc[flip_exp, "amount"]
        df.loc[flip_inc, "amount"] = -df.loc[flip_inc, "amount"]

    # --- duplicates
    df["_key"] = (df["date"].dt.strftime("%Y-%m-%d") + "|" + df["account_id"] + "|" + df["amount"].map("{:.2f}".format)
                  + "|" + df["description"].map(normalise_text))
    has_ids = (df["transaction_id"] != "").all() and len(df) > 0
    if has_ids:
        dup = df["transaction_id"].duplicated(keep="first")
        report.duplicates_removed = int(dup.sum())
        df = df[~dup]
        report.possible_duplicates_flagged = int(df["_key"].duplicated(keep=False).sum())
        if report.possible_duplicates_flagged:
            report.warnings.append(
                f"{report.possible_duplicates_flagged} rows share date/account/amount/description but have distinct "
                "transaction IDs; kept (may be genuine repeat purchases).")
    else:
        dup = df["_key"].duplicated(keep="first")
        report.duplicates_removed = int(dup.sum())
        df = df[~dup]
        occ = df.groupby("_key").cumcount().astype(str)
        gen = (df["_key"] + "#" + occ).map(_make_id)
        df["transaction_id"] = df["transaction_id"].where(df["transaction_id"] != "", gen)
    if report.duplicates_removed:
        report.warnings.append(f"{report.duplicates_removed} duplicate rows removed.")
    df = df.drop(columns=["_key"]).sort_values(["date", "transaction_id"], kind="mergesort").reset_index(drop=True)

    # --- types, transfers, refunds
    df = identify_types(df, report)

    # --- categories
    cat = df["category"]
    known = cat.isin(ALL_CATEGORIES)
    unknown_named = (cat != "") & ~known
    if unknown_named.any():
        report.warnings.append(f"{int(unknown_named.sum())} rows have custom category names (kept as given).")
    df["category_source"] = np.where(cat != "", "provided", "")
    need = df["category"] == ""
    tt = df["transaction_type"]
    m_inc = need & (tt == "income")
    df.loc[m_inc, "category"] = [income_category(d, m) for d, m in zip(df.loc[m_inc, "description"], df.loc[m_inc, "merchant"])]
    m_tr = need & (tt == "transfer")
    df.loc[m_tr, "category"] = df.loc[m_tr, "description"].map(transfer_category)
    df.loc[m_inc | m_tr, "category_source"] = "type_rule"
    m_sp = need & tt.isin(["expense", "refund"])
    if m_sp.any():
        cz = categoriser or Categoriser.default()
        pred = cz.predict(df.loc[m_sp, "description"], df.loc[m_sp, "merchant"])
        df.loc[m_sp, "category"] = pred["category"].to_numpy()
        df.loc[m_sp, "category_source"] = pred["category_source"].to_numpy()
    # refunds inherit the category of the latest earlier purchase at the same merchant when available
    for idx in df.index[(tt == "refund") & (df["category_source"] != "provided")]:
        r = df.loc[idx]
        prior = df[(df["transaction_type"] == "expense") & (df["merchant"] == r["merchant"]) & (df["date"] <= r["date"])]
        if len(prior):
            df.at[idx, "category"] = prior.iloc[-1]["category"]
            df.at[idx, "category_source"] = "refund_original"
    n_uncat = int(((df["category"] == UNCATEGORISED) & tt.isin(["expense", "refund"])).sum())
    if n_uncat:
        report.warnings.append(f"{n_uncat} spending rows could not be categorised ('{UNCATEGORISED}').")

    df["month"] = df["date"].dt.strftime("%Y-%m")
    report.rows_loaded = int(len(df))
    return df[OUTPUT_COLUMNS].reset_index(drop=True), report


def export_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df safe to open in spreadsheet software (formula-injection defused)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(defuse_formula)
    return out


def load_csv(source, filename: str = "upload.csv", categoriser: Categoriser | None = None):
    """Read + process in one call. Returns (DataFrame, IngestionReport)."""
    raw = read_csv_safely(source, filename)
    return process(raw, filename, categoriser)


def strip_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Remove type and category labels (used to test end-to-end inference on the synthetic data)."""
    out = df.copy()
    for c in ("transaction_type", "category"):
        if c in out.columns:
            out[c] = ""
    return out
