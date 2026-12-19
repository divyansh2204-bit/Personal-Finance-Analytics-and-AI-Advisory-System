"""Cloud demo mode (PFA_CLOUD_DEMO=1): per-session isolation, no disk writes, every page renders.

Each AppTest instance is a separate browser session with its own st.session_state, so two instances
model two visitors on one Streamlit Community Cloud server process.
"""
import hashlib
import os
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pfa import analytics as A
from pfa import db
from pfa.config import SAMPLE_CSV, default_budgets
from pfa.ingestion import load_csv, process, read_csv_safely

ROOT = Path(__file__).resolve().parents[1]
MESSY = ROOT / "data" / "sample" / "messy_upload_example.csv"
LOCAL_DB = ROOT / "data" / "finance.db"
MODELS = ROOT / "models"
PAGES = ["page_overview", "page_transactions", "page_spending", "page_budget", "page_recurring", "page_ai", "page_data"]
BANNER = "Public demo with synthetic data"
SCRIPT = f"""
import sys; sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
import app
getattr(app, st.session_state.get("_test_page", "page_overview"))()
"""


def _fingerprint(p: Path):
    if not p.exists():
        return None
    return p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()


def _models_state():
    return {f.name: _fingerprint(f) for f in sorted(MODELS.iterdir())} if MODELS.exists() else None


@pytest.fixture(scope="module", autouse=True)
def cloud_env(tmp_path_factory):
    sentinel = tmp_path_factory.mktemp("cloud") / "must_not_exist.db"
    keys = ("PFA_CLOUD_DEMO", "PFA_DB_PATH")
    old = {k: os.environ.get(k) for k in keys}
    os.environ["PFA_CLOUD_DEMO"], os.environ["PFA_DB_PATH"] = "1", str(sentinel)
    state = {"sentinel": sentinel, "local_db": _fingerprint(LOCAL_DB), "models": _models_state()}
    yield state
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="module")
def sample_rows():
    _, rep = process(read_csv_safely(SAMPLE_CSV, SAMPLE_CSV.name), SAMPLE_CSV.name)
    return rep.rows_loaded


def session(page="page_overview") -> AppTest:
    at = AppTest.from_string(SCRIPT, default_timeout=180)
    return goto(at, page)


def goto(at: AppTest, page: str) -> AppTest:
    at.session_state["_test_page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def engine(at: AppTest):
    return at.session_state["_pfa_engine"]


def tx(at: AppTest) -> pd.DataFrame:
    return db.load_transactions(engine=engine(at))


def click(at: AppTest, label_start: str) -> AppTest:
    btn = [b for b in at.button if b.label.startswith(label_start)]
    assert btn, f"no button starting with {label_start!r}: {[b.label for b in at.button]}"
    btn[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# a. every session starts with the full synthetic sample, in its own engine
def test_sessions_start_with_full_sample(sample_rows):
    a, b = session(), session()
    assert engine(a) is not engine(b)
    for at in (a, b):
        df = tx(at)
        assert len(df) == sample_rows
        assert (df["data_source"] == "SYNTHETIC").all()
        assert db.get_budgets(engine=engine(at)) == {k: v for k, v in default_budgets().items() if v > 0}
        assert any(BANNER in i.value for i in at.info)


# b. saving a budget in A does not change B
def test_budget_save_is_session_only():
    a, b = session("page_budget"), session("page_budget")
    before_b = db.get_budgets(engine=engine(b))
    cat = a.data_editor[0].value["category"].iloc[0]
    a.session_state["budget_editor"] = {"edited_rows": {0: {"monthly_budget": 12345.0}},
                                        "added_rows": [], "deleted_rows": []}
    a.run()
    click(a, "Save budgets")
    assert db.get_budgets(engine=engine(a))[cat] == 12345.0
    assert db.get_budgets(engine=engine(b)) == before_b
    assert before_b.get(cat) != 12345.0
    goto(b, "page_budget")  # B re-renders from its own (unchanged) session cache
    assert db.get_budgets(engine=engine(b)) == before_b


# c. a category correction in A does not appear in B
def test_category_edit_is_session_only():
    a, b = session("page_transactions"), session("page_transactions")
    [t for t in a.toggle if t.label.startswith("Edit categories")][0].set_value(True).run()
    view = a.data_editor[0].value
    tid, old = view["transaction_id"].iloc[0], view["category"].iloc[0]
    new = "Education" if old != "Education" else "Health"
    a.session_state["tx_editor"] = {"edited_rows": {0: {"category": new}}, "added_rows": [], "deleted_rows": []}
    a.run()
    click(a, "Save 1 category change")
    ra = tx(a).set_index("transaction_id").loc[tid]
    rb = tx(b).set_index("transaction_id").loc[tid]
    assert (ra["category"], ra["category_source"]) == (new, "user")
    assert rb["category"] == old and rb["category_source"] != "user"


# d. "Delete all transactions" in A leaves B intact
def test_delete_all_is_session_only(sample_rows):
    a, b = session("page_data"), session("page_data")
    [c for c in a.checkbox if c.label.startswith("I understand")][0].check().run()
    click(a, "Delete all transactions")
    assert len(tx(a)) == 0
    assert len(tx(b)) == sample_rows
    goto(a, "page_overview")  # A stays empty for the rest of its session (no re-seed), like the local app
    assert len(tx(a)) == 0
    assert any("No transactions loaded" in i.value for i in a.info)


# e. importing the messy CSV in A does not appear in B
def test_upload_is_session_only(sample_rows):
    a, b = session("page_data"), session("page_data")
    assert any("please do not upload real bank statements" in w.value for w in a.warning)
    a.file_uploader[0].set_value((MESSY.name, MESSY.read_bytes(), "text/csv")).run()
    assert not a.exception, [e.value for e in a.exception]
    click(a, "Confirm import")
    da, dbb = tx(a), tx(b)
    new_rows = da[da["data_source"] != "SYNTHETIC"]
    assert len(new_rows) > 0 and len(da) == sample_rows + len(new_rows)
    assert len(dbb) == sample_rows and (dbb["data_source"] == "SYNTHETIC").all()
    assert (new_rows["category_source"] == "ml").any()  # the startup-trained model was used for categorisation
    hist_a = db.import_history(engine=engine(a))
    assert MESSY.name in set(hist_a["filename"])
    assert MESSY.name not in set(db.import_history(engine=engine(b))["filename"])


def test_retrain_is_session_only():
    a, b = session("page_data"), session("page_data")
    click(a, "Retrain categoriser")
    assert "_pfa_model" in a.session_state
    assert "_pfa_model" not in b.session_state
    goto(a, "page_data")
    assert any("This session's retrained model" in m.value for m in a.markdown)


def test_ai_page_is_deterministic_and_never_contacts_ollama(monkeypatch):
    import app

    def boom():
        raise AssertionError("LLM client must not be requested in cloud mode")

    monkeypatch.setattr(app, "llm_client", boom)
    monkeypatch.setattr(app, "get_client", boom)
    at = session("page_ai")
    assert any(i.value == app.CLOUD_LLM_NOTE for i in at.info)
    toggle = [t for t in at.toggle if t.label == "Use local LLM to phrase answers"][0]
    assert toggle.disabled and toggle.value is False
    at.chat_input[0].set_value("Did I exceed my transportation budget?").run()
    assert not at.exception
    assert any("Transportation" in m.value for m in at.markdown)


# g. all 7 pages render without exceptions in cloud mode, plus the full st.navigation entry point
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_in_cloud_mode(page):
    at = session(page)
    assert any(BANNER in i.value for i in at.info)
    assert any("Educational tool, not financial advice" in c.value for c in at.caption)
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)


def test_main_entry_point_renders():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["Overview"]
    assert any("public demo" in c.value for c in at.sidebar.caption)


# 3. numeric equivalence: in-memory session engine vs the original file-based path
def test_numeric_equivalence_with_file_database(tmp_path):
    cloud = tx(session())
    cloud_budgets = db.get_budgets(engine=engine(session()))
    eng = db.get_engine(tmp_path / "local.db")          # original path, as scripts/init_db.py builds it
    df, rep = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    db.save_transactions(df, "replace", eng, filename=SAMPLE_CSV.name, report=rep)
    db.set_budgets(default_budgets(), eng)
    local, local_budgets = db.load_transactions(eng), db.get_budgets(eng)
    pd.testing.assert_frame_equal(cloud, local)
    assert cloud_budgets == local_budgets
    m = A.all_months(local)[-1]
    pd.testing.assert_frame_equal(A.monthly_summary(cloud), A.monthly_summary(local))
    pd.testing.assert_series_equal(A.category_totals(cloud, m, m), A.category_totals(local, m, m))
    pd.testing.assert_frame_equal(A.budget_variance(cloud, cloud_budgets, m), A.budget_variance(local, local_budgets, m))


# f. no database file and no model file is written in cloud mode (runs last in this module)
def test_zz_no_files_written(cloud_env):
    assert not cloud_env["sentinel"].exists(), "PFA_DB_PATH file was created in cloud mode"
    assert _fingerprint(LOCAL_DB) == cloud_env["local_db"], "data/finance.db was created or modified"
    assert _models_state() == cloud_env["models"], "models/ was modified"
