"""Train the categorisation model and save it to models/ (gitignored; regenerate any time).

Usage:
  .venv/bin/python scripts/train_classifier.py            # train on the SYNTHETIC sample CSV
  .venv/bin/python scripts/train_classifier.py --from-db  # train on labelled rows in the local SQLite DB
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfa import db  # noqa: E402
from pfa.categorise import MODEL_PATH, save_model, train_from_dataframe  # noqa: E402
from pfa.config import SAMPLE_CSV  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-db", action="store_true")
    a = ap.parse_args()
    if a.from_db:
        df, src = db.load_transactions(), "local database"
    else:
        df, src = pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False), f"{SAMPLE_CSV.name} (SYNTHETIC)"
    pipe, meta = train_from_dataframe(df, src)
    save_model(pipe, meta)
    print(f"Saved {MODEL_PATH} trained on {meta['n_rows']} rows from {src}; {len(meta['categories'])} categories.")
