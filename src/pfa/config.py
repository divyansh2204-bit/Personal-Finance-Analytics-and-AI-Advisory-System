"""Configuration loading: settings.toml, category rules, default budgets and .env values."""
from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_CSV = DATA_DIR / "sample" / "synthetic_transactions.csv"
TEMPLATE_CSV = DATA_DIR / "sample" / "transactions_template.csv"

try:  # optional; app works without python-dotenv or a .env file
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # pragma: no cover
    pass

EXPENSE_CATEGORIES = [
    "Rent & Housing", "Groceries", "Food & Dining", "Transportation", "Utilities",
    "Subscriptions", "Shopping", "Education", "Health", "Entertainment",
    "Insurance", "Cash Withdrawal", "Fees & Charges",
]
INCOME_CATEGORIES = ["Salary", "Interest", "Other Income"]
TRANSFER_CATEGORIES = ["Transfer", "Credit Card Payment", "Investments"]
UNCATEGORISED = "Uncategorised"
ALL_CATEGORIES = EXPENSE_CATEGORIES + INCOME_CATEGORIES + TRANSFER_CATEGORIES + [UNCATEGORISED]
TRANSACTION_TYPES = ["income", "expense", "refund", "transfer"]


@lru_cache(maxsize=1)
def settings() -> dict:
    with open(CONFIG_DIR / "settings.toml", "rb") as fh:
        return tomllib.load(fh)


@lru_cache(maxsize=1)
def category_rules() -> dict:
    with open(CONFIG_DIR / "category_rules.json", encoding="utf-8") as fh:
        return json.load(fh)


def default_budgets() -> dict[str, float]:
    with open(CONFIG_DIR / "default_budgets.json", encoding="utf-8") as fh:
        return {k: float(v) for k, v in json.load(fh)["budgets"].items()}


@dataclass(frozen=True)
class LLMSettings:
    host: str
    model: str
    enabled: bool


def llm_settings() -> LLMSettings:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return LLMSettings(
        host=host,
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        enabled=os.getenv("PFA_USE_LLM", "1").strip() not in {"0", "false", "False", "no"},
    )


def db_path() -> Path:
    p = Path(os.getenv("PFA_DB_PATH", "data/finance.db"))
    return p if p.is_absolute() else PROJECT_ROOT / p
