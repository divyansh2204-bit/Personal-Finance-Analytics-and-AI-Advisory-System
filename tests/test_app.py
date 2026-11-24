"""Smoke test: every dashboard page renders without exceptions (temporary DB, LLM disabled)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

from pfa import db
from pfa.config import SAMPLE_CSV, default_budgets
from pfa.ingestion import load_csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["page_overview", "page_transactions", "page_spending", "page_budget", "page_recurring", "page_ai", "page_data"]


@pytest.fixture(scope="module", autouse=True)
def temp_db(tmp_path_factory):
    p = tmp_path_factory.mktemp("app") / "app.db"
    old = {k: os.environ.get(k) for k in ("PFA_DB_PATH", "PFA_USE_LLM")}
    os.environ["PFA_DB_PATH"], os.environ["PFA_USE_LLM"] = str(p), "0"
    df, rep = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    db.save_transactions(df, "replace", db.get_engine(p))
    db.set_budgets(default_budgets(), db.get_engine(p))
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_string(f"import sys; sys.path.insert(0, {ROOT!r}); import app; app.{page}()", default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Educational tool, not financial advice" in c.value for c in at.caption)
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)


def test_ai_page_answers_question():
    at = AppTest.from_string(f"import sys; sys.path.insert(0, {ROOT!r}); import app; app.page_ai()", default_timeout=120)
    at.run()
    at.chat_input[0].set_value("Did I exceed my transportation budget?").run()
    assert not at.exception
    assert any("Transportation" in m.value for m in at.markdown)
