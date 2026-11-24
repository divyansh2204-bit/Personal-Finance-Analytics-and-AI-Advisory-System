"""Local SQLite storage via SQLAlchemy. No other database is used or touched."""
from __future__ import annotations

import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import (Column, DateTime, Float, Integer, MetaData, String, Table, create_engine, delete,
                        insert, select, text)
from sqlalchemy.engine import Engine

from .config import db_path

metadata = MetaData()

transactions = Table(
    "transactions", metadata,
    Column("transaction_id", String, primary_key=True),
    Column("date", String, nullable=False, index=True),      # ISO YYYY-MM-DD
    Column("month", String, nullable=False, index=True),     # YYYY-MM
    Column("description", String, nullable=False),
    Column("merchant", String),
    Column("amount", Float, nullable=False),
    Column("transaction_type", String, nullable=False, index=True),
    Column("account_id", String, nullable=False),
    Column("category", String, index=True),
    Column("payment_method", String),
    Column("data_source", String),
    Column("type_source", String),
    Column("category_source", String),
    Column("transfer_group", String),
)

budgets = Table(
    "budgets", metadata,
    Column("category", String, primary_key=True),
    Column("monthly_budget", Float, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

import_log = Table(
    "import_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("imported_at", DateTime, nullable=False),
    Column("filename", String),
    Column("rows_in", Integer),
    Column("rows_loaded", Integer),
    Column("rows_rejected", Integer),
    Column("duplicates_removed", Integer),
    Column("mode", String),
)

TX_COLS = [c.name for c in transactions.columns]
_engines: dict[str, Engine] = {}


def get_engine(path: Path | str | None = None) -> Engine:
    p = Path(path) if path else db_path()
    key = str(p)
    if key not in _engines:
        if key != ":memory:":
            p.parent.mkdir(parents=True, exist_ok=True)
            new = not p.exists()
        eng = create_engine(f"sqlite:///{p}" if key != ":memory:" else "sqlite://", future=True)
        metadata.create_all(eng)
        if key != ":memory:" and new:
            try:  # owner read/write only: the file may contain personal financial data
                os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        _engines[key] = eng
    return _engines[key]


def _to_rows(df: pd.DataFrame) -> list[dict]:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    for c in TX_COLS:
        if c not in d.columns:
            d[c] = ""
    return d[TX_COLS].to_dict("records")


def save_transactions(df: pd.DataFrame, mode: str = "replace", engine: Engine | None = None,
                      filename: str = "", report=None) -> int:
    """mode='replace' wipes existing transactions; 'append' skips IDs already stored. Returns rows inserted."""
    eng = engine or get_engine()
    rows = _to_rows(df)
    with eng.begin() as conn:
        if mode == "replace":
            conn.execute(delete(transactions))
            existing = set()
        else:
            existing = set(conn.execute(select(transactions.c.transaction_id)).scalars())
        new_rows = [r for r in rows if r["transaction_id"] not in existing]
        if new_rows:
            conn.execute(insert(transactions), new_rows)
        conn.execute(insert(import_log).values(
            imported_at=datetime.now(timezone.utc), filename=filename, mode=mode,
            rows_in=getattr(report, "rows_in", len(df)), rows_loaded=len(new_rows),
            rows_rejected=getattr(report, "rows_rejected", 0),
            duplicates_removed=getattr(report, "duplicates_removed", 0) + (len(rows) - len(new_rows)),
        ))
    return len(new_rows)


def load_transactions(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    with eng.connect() as conn:
        df = pd.read_sql(select(transactions), conn)
    if len(df):
        df["date"] = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)
    return df.sort_values(["date", "transaction_id"], kind="mergesort").reset_index(drop=True)


def clear_transactions(engine: Engine | None = None) -> None:
    eng = engine or get_engine()
    with eng.begin() as conn:
        conn.execute(delete(transactions))
        conn.execute(delete(import_log))


def get_budgets(engine: Engine | None = None) -> dict[str, float]:
    eng = engine or get_engine()
    with eng.connect() as conn:
        return {r.category: float(r.monthly_budget) for r in conn.execute(select(budgets))}


def set_budgets(values: dict[str, float], engine: Engine | None = None, replace: bool = True) -> None:
    eng = engine or get_engine()
    now = datetime.now(timezone.utc)
    clean = {}
    for k, v in values.items():
        v = float(v)
        if v < 0 or v != v or v > 1e9:
            raise ValueError(f"Invalid budget for {k}: {v}")
        if v > 0:
            clean[str(k)[:60]] = round(v, 2)
    with eng.begin() as conn:
        if replace:
            conn.execute(delete(budgets))
        for k, v in clean.items():
            conn.execute(delete(budgets).where(budgets.c.category == k))
            conn.execute(insert(budgets).values(category=k, monthly_budget=v, updated_at=now))


def import_history(engine: Engine | None = None) -> pd.DataFrame:
    eng = engine or get_engine()
    with eng.connect() as conn:
        return pd.read_sql(select(import_log).order_by(import_log.c.id.desc()), conn)


def monthly_summary_sql(engine: Engine | None = None) -> pd.DataFrame:
    """Monthly income / spending computed in SQL (used to cross-check the pandas analytics)."""
    eng = engine or get_engine()
    q = text("""
        SELECT month,
               SUM(CASE WHEN transaction_type = 'income'  THEN amount ELSE 0 END)  AS income,
               -SUM(CASE WHEN transaction_type = 'expense' THEN amount ELSE 0 END) AS gross_expenses,
               SUM(CASE WHEN transaction_type = 'refund'  THEN amount ELSE 0 END)  AS refunds
        FROM transactions GROUP BY month ORDER BY month
    """)
    with eng.connect() as conn:
        df = pd.read_sql(q, conn)
    df["expenses"] = df["gross_expenses"] - df["refunds"]
    return df


def update_categories(changes: dict[str, str], engine: Engine | None = None) -> int:
    """User corrections: {transaction_id: new_category}. Marks category_source='user'."""
    from sqlalchemy import update

    eng = engine or get_engine()
    n = 0
    with eng.begin() as conn:
        for tid, cat in changes.items():
            cat = str(cat).strip()[:60]
            if not cat:
                continue
            res = conn.execute(update(transactions).where(transactions.c.transaction_id == str(tid))
                               .values(category=cat, category_source="user"))
            n += res.rowcount
    return n
