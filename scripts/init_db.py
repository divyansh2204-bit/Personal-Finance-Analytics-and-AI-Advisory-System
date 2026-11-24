"""(Re)build the local SQLite database from the SYNTHETIC sample and load example budgets.

Usage:  .venv/bin/python scripts/init_db.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfa import db  # noqa: E402
from pfa.config import SAMPLE_CSV, db_path, default_budgets  # noqa: E402
from pfa.ingestion import load_csv  # noqa: E402

if __name__ == "__main__":
    if not SAMPLE_CSV.exists():
        sys.exit("Sample CSV missing: run scripts/generate_data.py first.")
    df, rep = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    n = db.save_transactions(df, mode="replace", filename=SAMPLE_CSV.name, report=rep)
    db.set_budgets(default_budgets())
    print(f"Loaded {n} SYNTHETIC transactions into {db_path()} (rejected={rep.rows_rejected}, "
          f"duplicates={rep.duplicates_removed}); example budgets set.")
