"""Generate the seeded SYNTHETIC dataset, messy upload example and CSV template.

Usage:  .venv/bin/python scripts/generate_data.py [--seed 20250101]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pfa.synthetic import DEFAULT_SEED, write_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sample")
    a = ap.parse_args()
    meta = write_all(a.out, a.seed)
    print(f"SYNTHETIC data written to {a.out} ({meta['n_rows']} rows, seed={a.seed})")
