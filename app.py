"""Personal Finance Analytics and AI Advisory System — Streamlit dashboard.

Educational tool, not financial advice. Data stays local (SQLite); the only network call
is to a local Ollama server, and only when the user enables LLM explanations.

Run:  .venv/bin/streamlit run app.py

Cloud demo mode (PFA_CLOUD_DEMO, default "1" on the streamlit-cloud-demo branch): every browser
session gets its own in-memory SQLite database seeded with the SYNTHETIC sample, the categoriser
is trained in memory at startup, LLM phrasing is off, and nothing is written to disk.
PFA_CLOUD_DEMO=0 restores the original local behaviour. See DEPLOYMENT.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from pfa import analytics as A  # noqa: E402
from pfa import assistant as S  # noqa: E402
from pfa import charts as C  # noqa: E402
from pfa import db  # noqa: E402
from pfa.categorise import MODEL_META_PATH, MODEL_PATH, Categoriser, save_model, train_from_dataframe  # noqa: E402
from pfa.config import (ALL_CATEGORIES, DATA_DIR, EXPENSE_CATEGORIES, SAMPLE_CSV, TEMPLATE_CSV,  # noqa: E402
                        db_path, default_budgets, llm_settings, settings)
from pfa.formatting import format_inr as inr  # noqa: E402
from pfa.formatting import format_pct as pct  # noqa: E402
from pfa.ingestion import IngestionError, export_safe, process, read_csv_safely  # noqa: E402
from pfa.llm import get_client  # noqa: E402

DISCLAIMER = ("**Educational tool, not financial advice.** Figures are computed from the loaded transactions "
              "for budgeting and learning purposes only. Nothing here is investment, tax, legal or credit advice.")
REPO_URL = "https://github.com/divyansh2204-bit/Personal-Finance-Analytics-and-AI-Advisory-System"
MESSY_CSV = DATA_DIR / "sample" / "messy_upload_example.csv"
CLOUD_BANNER = ("Public demo with synthetic data. Your changes affect only your own session and reset when you "
                f"close the tab. [Source code on GitHub]({REPO_URL})")
CLOUD_LLM_NOTE = ("This online demo shows the deterministic answers, which compute every figure directly from the "
                  "transactions. In the local version, an optional local LLM (Ollama, qwen2.5:7b) rephrases these "
                  "answers, and its draft is shown only if every number passes the grounding check.")
UPLOAD_WARNING = ("Public demo: please do not upload real bank statements. Uploaded data stays only in your browser "
                  "session and is discarded when you close the tab.")


# ---------------------------------------------------------------- cloud demo switch
def cloud_demo() -> bool:
    """The single place PFA_CLOUD_DEMO is read. Default ON on this branch; "0" gives the local behaviour."""
    return os.getenv("PFA_CLOUD_DEMO", "1").strip().lower() not in {"0", "false", "no", "off"}


def wording(local: str, cloud: str) -> str:
    return cloud if cloud_demo() else local


def new_session_engine():
    """A private in-memory SQLite database. Not db.get_engine(":memory:"): that one is shared per process."""
    eng = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}, future=True)
    db.metadata.create_all(eng)
    return eng


def session_engine():
    """Cloud mode: this browser session's engine, created and seeded on first use. Local mode: None, so the
    db.* functions fall back to the shared file database exactly as before."""
    if not cloud_demo():
        return None
    eng = st.session_state.get("_pfa_engine")
    if eng is None:
        eng = st.session_state["_pfa_engine"] = new_session_engine()
        st.session_state["autoloaded"] = True  # the seed below is this session's auto-load
        if SAMPLE_CSV.exists():
            load_sample()
    return eng


# ---------------------------------------------------------------- categoriser (cloud mode)
@st.cache_resource(show_spinner="Training the categoriser on the synthetic sample…")
def base_model():
    """One read-only model per server process, trained like scripts/train_classifier.py. Never saved to disk."""
    df = pd.read_csv(SAMPLE_CSV, dtype=str, keep_default_na=False)
    return train_from_dataframe(df, f"{SAMPLE_CSV.name} (SYNTHETIC)")


def active_model():
    """(pipeline, meta, label) in cloud mode: this session's retrained model if any, else the startup model."""
    if "_pfa_model" in st.session_state:
        pipe, meta = st.session_state["_pfa_model"]
        return pipe, meta, "This session's retrained model"
    pipe, meta = base_model()
    return pipe, meta, "Base model trained at app startup from the synthetic sample"


def active_categoriser() -> Categoriser | None:
    """Cloud mode: a Categoriser configured like Categoriser.default() but with the in-memory model.
    Local mode: None, so process() uses Categoriser.default() (models/ file or rules) as before."""
    if not cloud_demo():
        return None
    cfg = settings().get("classifier", {})
    strategy = cfg.get("strategy", "hybrid")
    model = active_model()[0] if strategy != "rules" else None
    if model is None:
        strategy = "rules"
    return Categoriser(model=model, strategy=strategy, min_confidence=float(cfg.get("min_confidence", 0.4)))


# ---------------------------------------------------------------- data access
@st.cache_data(show_spinner=False)
def _load_data_shared() -> pd.DataFrame:
    return db.load_transactions()


@st.cache_data(show_spinner=False)
def _load_budgets_shared() -> dict:
    return db.get_budgets()


def _session_cached(name, fn):
    cache = st.session_state.setdefault("_pfa_cache", {})
    if name not in cache:
        cache[name] = fn()
    return cache[name].copy()  # callers get a copy, as with st.cache_data


def load_data() -> pd.DataFrame:
    if not cloud_demo():
        return _load_data_shared()
    eng = session_engine()
    return _session_cached("data", lambda: db.load_transactions(engine=eng))


def load_budgets() -> dict:
    if not cloud_demo():
        return _load_budgets_shared()
    eng = session_engine()
    return _session_cached("budgets", lambda: db.get_budgets(engine=eng))


def refresh():
    if cloud_demo():
        st.session_state.pop("_pfa_cache", None)  # this session only
    else:
        _load_data_shared.clear()
        _load_budgets_shared.clear()


def load_sample():
    eng = session_engine()
    df, rep = process(read_csv_safely(SAMPLE_CSV, SAMPLE_CSV.name), SAMPLE_CSV.name,
                      categoriser=active_categoriser())
    db.save_transactions(df, "replace", filename=SAMPLE_CSV.name, report=rep, engine=eng)
    if not db.get_budgets(engine=eng):
        db.set_budgets(default_budgets(), engine=eng)
    refresh()
    return rep


@st.cache_resource(ttl=60, show_spinner=False)
def llm_client():
    return get_client()


def is_synthetic(df: pd.DataFrame) -> bool:
    return len(df) > 0 and (df["data_source"] == "SYNTHETIC").any()


def notices(df: pd.DataFrame):
    if cloud_demo():
        st.info(CLOUD_BANNER, icon="🌐")
    st.caption(DISCLAIMER)
    if is_synthetic(df):
        share = (df["data_source"] == "SYNTHETIC").mean() * 100
        st.warning(f"🧪 **SYNTHETIC DATA** — {share:.0f}% of loaded transactions are fictional, generated by "
                   "`scripts/generate_data.py`. No real person, account or merchant is represented.", icon="⚠️")


def month_picker(df, key, label="Month", default_latest=True):
    months = A.all_months(df)
    return st.selectbox(label, months[::-1], index=0 if default_latest else len(months) - 1, key=key,
                        format_func=A.month_label)


def require_data(df) -> bool:
    if df.empty:
        st.info("No transactions loaded. Go to **Data Management** to load the synthetic sample or upload a CSV.")
        return False
    return True


# ---------------------------------------------------------------- pages
def page_overview():
    df = load_data()
    st.title("Overview")
    notices(df)
    if not require_data(df):
        return
    ms = A.monthly_summary(df)
    c0, c1 = st.columns([1, 3])
    with c0:
        m = month_picker(df, "ov_month")
    prev = A.previous_month(m)
    cur = ms.loc[m]
    pr = ms.loc[prev] if prev in ms.index else None

    def delta(col):
        return None if pr is None else inr(cur[col] - pr[col])

    k = st.columns(4)
    k[0].metric("Income", inr(cur["income"]), delta("income"), help="Sum of income rows; transfers excluded.")
    k[1].metric("Spending", inr(cur["expenses"]), delta("expenses"), delta_color="inverse",
                help="Expenses minus refunds; transfers, card bill payments and investments excluded.")
    k[2].metric("Net cash flow", inr(cur["net_cash_flow"]), delta("net_cash_flow"), help="Income − spending.")
    sr = cur["savings_rate_pct"]
    k[3].metric("Savings rate", "n/a (no income)" if pd.isna(sr) else pct(sr),
                help="(Income − spending) / income. Undefined when income is zero.")
    pt = A.period_totals(df)
    st.caption(f"Comparisons are against {A.month_label(prev)}. Whole period {A.month_label(pt['months'][0])} – "
               f"{A.month_label(pt['months'][-1])}: income {inr(pt['income'])}, spending {inr(pt['expenses'])}, "
               f"net {inr(pt['net_cash_flow'])}, savings rate "
               f"{'n/a' if pt['savings_rate_pct'] is None else pct(pt['savings_rate_pct'])}.")
    if pt["zero_income_months"]:
        st.info("Months with no recorded income (savings rate undefined): "
                + ", ".join(A.month_label(x) for x in pt["zero_income_months"]))
    pm = A.partial_months(df)
    if pm:
        st.info("Possibly partial months (data starts late or ends early): " + ", ".join(A.month_label(x) for x in pm))
    st.plotly_chart(C.income_vs_expenses(ms), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(C.net_cash_flow(ms), width="stretch")
    b.plotly_chart(C.savings_rate(ms), width="stretch")
    with st.expander("Monthly summary table"):
        show = ms.copy()
        show.index = [A.month_label(i) for i in show.index]
        st.dataframe(show, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="₹%.0f") for c in
            ["income", "gross_expenses", "refunds", "transfers_out_excluded", "expenses", "net_cash_flow"]} |
            {"savings_rate_pct": st.column_config.NumberColumn("savings rate %", format="%.1f")})


def page_transactions():
    df = load_data()
    st.title("Transactions")
    notices(df)
    if not require_data(df):
        return
    months = A.all_months(df)
    f1, f2, f3 = st.columns([2, 2, 3])
    with f1:
        rng = st.select_slider("Months", options=months, value=(months[0], months[-1]), format_func=A.month_label)
    with f2:
        accts = st.multiselect("Accounts", sorted(df["account_id"].unique()))
        types = st.multiselect("Types", ["income", "expense", "refund", "transfer"])
    with f3:
        cats = st.multiselect("Categories", sorted(df["category"].unique()))
        q = st.text_input("Search description / merchant", max_chars=100)
    sub = A.filter_df(df, rng[0], rng[1], accts or None, cats or None)
    if types:
        sub = sub[sub["transaction_type"].isin(types)]
    if q:
        ql = q.lower()
        sub = sub[sub["description"].str.lower().str.contains(ql, regex=False)
                  | sub["merchant"].str.lower().str.contains(ql, regex=False)]
    lo, hi = float(df["amount"].min()), float(df["amount"].max())
    amt = st.slider("Amount range (₹, negative = money out)", lo, hi, (lo, hi), step=50.0)
    sub = sub[(sub["amount"] >= amt[0]) & (sub["amount"] <= amt[1])]
    st.caption(f"{len(sub)} of {len(df)} transactions. Inflows {inr(sub.loc[sub.amount > 0, 'amount'].sum())}, "
               f"outflows {inr(-sub.loc[sub.amount < 0, 'amount'].sum())} (all types, including transfers).")
    cols = ["transaction_id", "date", "description", "merchant", "amount", "transaction_type", "account_id",
            "category", "payment_method", "category_source", "type_source", "data_source"]
    edit = st.toggle(wording(
        "Edit categories (corrections are saved locally and can be used to retrain the categoriser)",
        "Edit categories (corrections are kept only for your browser session and can be used to retrain the "
        "categoriser)"))
    view = sub[cols].sort_values("date", ascending=False)
    if edit:
        view = view.head(500)
        st.caption("Editing the 500 most recent matching rows.")
        edited = st.data_editor(
            view, width="stretch", hide_index=True, disabled=[c for c in cols if c != "category"],
            column_config={"category": st.column_config.SelectboxColumn(options=ALL_CATEGORIES, required=True),
                           "amount": st.column_config.NumberColumn(format="₹%.2f"),
                           "date": st.column_config.DateColumn(format="YYYY-MM-DD")}, key="tx_editor")
        changed = edited[edited["category"] != view["category"]]
        if st.button(f"Save {len(changed)} category change(s)", disabled=changed.empty):
            n = db.update_categories(dict(zip(changed["transaction_id"], changed["category"])),
                                     engine=session_engine())
            refresh()
            st.success(f"Updated {n} rows.")
            st.rerun()
    else:
        st.dataframe(view, width="stretch", hide_index=True, height=560, column_config={
            "amount": st.column_config.NumberColumn(format="₹%.2f"),
            "date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    st.download_button("Download filtered CSV", export_safe(view).to_csv(index=False).encode("utf-8"),
                       "transactions_filtered.csv", "text/csv")


def page_spending():
    df = load_data()
    st.title("Spending Analysis")
    notices(df)
    if not require_data(df):
        return
    months = A.all_months(df)
    rng = st.select_slider("Period", options=months, value=(months[0], months[-1]), format_func=A.month_label)
    sub = A.filter_df(df, rng[0], rng[1])
    sel_months = [m for m in months if rng[0] <= m <= rng[1]]
    tot = A.category_totals(sub)
    av = A.average_monthly_spending(df, rng[0], rng[1])
    k = st.columns(3)
    k[0].metric("Total spending in period", inr(tot.sum()))
    k[1].metric("Average monthly spending", inr(av["total"]), help="Mean over all months in the period, zero months included.")
    k[2].metric("Months", av["n_months"])
    a, b = st.columns([2, 3])
    a.plotly_chart(C.category_bars(tot, "Spending by category (share of period total)"), width="stretch")
    b.plotly_chart(C.category_stacked(A.category_by_month(sub, sel_months)), width="stretch")

    st.subheader("Category trend")
    pv = A.category_by_month(df)
    cat = st.selectbox("Category", [c for c in tot.index] or EXPENSE_CATEGORIES)
    if cat in pv.columns:
        st.plotly_chart(C.category_line(pv[cat], cat, av["by_category"].get(cat)), width="stretch")

    st.subheader("Month-over-month changes")
    m = month_picker(df, "sp_month")
    mom = A.mom_changes(df, m)
    cfg = settings()["changes"]
    st.caption(f"{A.month_label(m)} vs {A.month_label(mom.attrs['previous_month'])}. 'Notable' = change of at least "
               f"{inr(cfg['min_abs_change_inr'])} and at least {cfg['min_pct_change']:.0f}% (configurable heuristic in "
               "configs/settings.toml, not a financial standard).")
    show = mom.copy()
    show["notable"] = show["notable"].map({True: "◆ notable", False: ""})
    st.dataframe(show, width="stretch", column_config={
        "previous": st.column_config.NumberColumn(format="₹%.0f"), "current": st.column_config.NumberColumn(format="₹%.0f"),
        "abs_change": st.column_config.NumberColumn("change", format="₹%.0f"),
        "pct_change": st.column_config.NumberColumn("change %", format="%.1f%%")})

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Largest expenses")
        le = A.largest_expenses(df, 10, rng[0], rng[1])
        st.dataframe(le, width="stretch", hide_index=True,
                     column_config={"spend": st.column_config.NumberColumn(format="₹%.0f"),
                                    "date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    with c2:
        st.subheader("Linear trend per category")
        tr = A.expense_trends(df)
        st.caption("Least-squares slope of monthly spending over all months. Sensitive to one-off purchases.")
        st.dataframe(tr, width="stretch", column_config={
            "slope_per_month": st.column_config.NumberColumn("₹ / month", format="₹%.0f"),
            "mean": st.column_config.NumberColumn("monthly mean", format="₹%.0f"),
            "slope_pct_of_mean": st.column_config.NumberColumn("slope % of mean", format="%.1f%%")})


def page_budget():
    df = load_data()
    st.title("Budget Tracker")
    notices(df)
    if not require_data(df):
        return
    budgets = load_budgets()
    st.caption(wording("Budgets are your own monthly limits per category, stored only in the local SQLite database. ",
                       "Budgets are your own monthly limits per category, kept only for your browser session. ")
               + "Over/within is a plain comparison with the number you set; it is not a judgement about what is "
               "financially appropriate.")
    with st.expander("Edit monthly budgets", expanded=not budgets):
        cats = sorted(set(EXPENSE_CATEGORIES) | set(budgets))
        bdf = pd.DataFrame({"category": cats, "monthly_budget": [budgets.get(c, 0.0) for c in cats]})
        ed = st.data_editor(bdf, hide_index=True, width="stretch", disabled=["category"], column_config={
            "monthly_budget": st.column_config.NumberColumn("Monthly budget (₹, 0 = none)", min_value=0, max_value=1e8,
                                                            step=100, format="₹%.0f")}, key="budget_editor")
        b1, b2 = st.columns(2)
        if b1.button("Save budgets", type="primary"):
            db.set_budgets(dict(zip(ed["category"], ed["monthly_budget"].fillna(0))), engine=session_engine())
            refresh()
            st.success(wording("Budgets saved locally.", "Budgets saved for your browser session."))
            st.rerun()
        if b2.button("Reset to example budgets"):
            db.set_budgets(default_budgets(), engine=session_engine())
            refresh()
            st.rerun()
    if not budgets:
        st.info("Set at least one budget above.")
        return
    m = month_picker(df, "bu_month")
    bv = A.budget_variance(df, budgets, m)
    over = bv[bv["status"] == "over budget"]
    k = st.columns(3)
    k[0].metric("Budgeted categories", int(bv["budget"].notna().sum()))
    k[1].metric("Over budget", len(over))
    k[2].metric("Total budget vs actual", f"{inr(bv['actual'][bv['budget'].notna()].sum())} / {inr(bv['budget'].sum())}")
    st.plotly_chart(C.budget_vs_actual(bv), width="stretch")
    show = bv.copy()
    show["status"] = show["status"].map({"over budget": "🔴 over budget", "within budget": "🟢 within budget",
                                         "no budget": "⚪ no budget"})
    warn = settings()["budget"]["warn_ratio"] * 100
    show["note"] = [("near limit (≥{:.0f}% used)".format(warn) if (s == "🟢 within budget" and u >= warn) else "")
                    for s, u in zip(show["status"], show["used_pct"].fillna(0))]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "budget": st.column_config.NumberColumn(format="₹%.0f"), "actual": st.column_config.NumberColumn(format="₹%.0f"),
        "variance": st.column_config.NumberColumn("budget − actual", format="₹%.0f"),
        "variance_pct": st.column_config.NumberColumn("(actual − budget)/budget", format="%.1f%%"),
        "used_pct": st.column_config.ProgressColumn("used", format="%.0f%%", min_value=0, max_value=150)})

    st.subheader("Historical budget performance")
    st.caption("Each month is compared with the *current* budget (budget changes are not versioned).")
    long, summ = A.budget_history(df, budgets)
    st.dataframe(summ, width="stretch", column_config={
        "avg_actual": st.column_config.NumberColumn("average actual", format="₹%.0f"),
        "budget": st.column_config.NumberColumn(format="₹%.0f"),
        "share_months_over_pct": st.column_config.NumberColumn("% months over", format="%.0f%%")})
    hc = st.selectbox("Category history", list(summ.index))
    st.plotly_chart(C.budget_history_chart(long, hc), width="stretch")


def page_recurring():
    df = load_data()
    st.title("Recurring Expenses")
    notices(df)
    if not require_data(df):
        return
    inc_tr = st.toggle("Include recurring transfers / investments (e.g. SIPs)")
    rec = A.detect_recurring(df, include_transfers=inc_tr)
    cfg = settings()["recurring"]
    st.caption(f"Detection rule: same merchant, at least {cfg['min_occurrences']} payments, regular gap (weekly / monthly / "
               f"bi-monthly / quarterly, ±{cfg['interval_tolerance'] * 100:.0f}%), amount variation (CV) ≤ 0.5; 'fixed' if "
               f"CV ≤ {cfg['max_amount_cv']}. 'Active' = last payment within 1.5 periods of the data end.")
    if rec.empty:
        st.info("No recurring payments detected.")
        return
    act = rec[rec["active"]]
    k = st.columns(3)
    k[0].metric("Active recurring", len(act))
    k[1].metric("Monthly-equivalent total", inr(act["monthly_equivalent"].sum()))
    k[2].metric("Stopped", int((~rec["active"]).sum()))
    st.plotly_chart(C.recurring_bars(act), width="stretch")
    show = rec.copy()
    show["active"] = show["active"].map({True: "● active", False: "○ stopped"})
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "typical_amount": st.column_config.NumberColumn(format="₹%.2f"),
        "last_amount": st.column_config.NumberColumn(format="₹%.2f"),
        "monthly_equivalent": st.column_config.NumberColumn(format="₹%.0f")})


def page_ai():
    df = load_data()
    st.title("AI Insights")
    notices(df)
    if not require_data(df):
        return
    cfg = llm_settings()
    client = llm_client() if (cfg.enabled and not cloud_demo()) else None  # cloud: never contact Ollama
    c1, c2 = st.columns([3, 2])
    with c2:
        if cloud_demo():
            st.info(CLOUD_LLM_NOTE, icon="⚪")
        elif client:
            st.success(f"Local model available: `{cfg.model}` at {cfg.host}", icon="🟢")
        elif not cfg.enabled:
            st.info("LLM disabled (PFA_USE_LLM=0). Deterministic answers only.", icon="⚪")
        else:
            st.info("Local Ollama model not reachable. Answers are deterministic summaries (fully functional).", icon="⚪")
        use_llm = st.toggle("Use local LLM to phrase answers", value=client is not None,
                            disabled=client is None or cloud_demo(),
                            help="Only aggregated facts for your question are sent, and only to the local Ollama "
                                 "server. Every number in the LLM answer is checked against those facts.")
        st.caption("How it works: your question → intent → figures computed with pandas → (optional) local LLM explains "
                   "those figures → grounding check. If the LLM uses any number that is not in the computed facts, "
                   "its answer is discarded and the deterministic summary is shown.")
    with c1:
        st.write("**Try:**")
        ex_cols = st.columns(2)
        for i, ex in enumerate(S.EXAMPLE_QUESTIONS):
            if ex_cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
                st.session_state["pending_q"] = ex
    q = st.chat_input("Ask about your spending, budgets, cash flow…")
    q = q or st.session_state.pop("pending_q", None)
    hist = st.session_state.setdefault("chat", [])
    if q:
        with st.spinner("Computing…"):
            ans = S.ask(df, q, load_budgets(), client, use_llm=use_llm)
        hist.append(ans)
    if hist and st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.rerun()
    for ans in reversed(hist[-10:]):
        with st.chat_message("user"):
            st.write(ans.question)
        with st.chat_message("assistant"):
            st.markdown(ans.text.replace("$", r"\$"))
            badge = {"llm": "🟢 LLM explanation — all numbers verified against computed facts",
                     "deterministic": "⚙️ Deterministic summary (computed directly)",
                     "deterministic (LLM answer failed grounding)":
                         "🟠 LLM draft rejected (unsupported numbers) — deterministic summary shown",
                     "deterministic (out of scope for LLM)":
                         "⚪ Projection / hypothetical request — not sent to the LLM; closest verified figure shown"}[ans.source]
            st.caption(f"{badge} · intent: `{ans.intent}` (router: {ans.router})")
            with st.expander("Verified facts and audit trail"):
                st.write("**Deterministic summary**")
                st.write(ans.deterministic_text.replace("$", r"\$"))
                if ans.llm_text is not None:
                    st.write("**LLM draft**")
                    st.write(ans.llm_text.replace("$", r"\$"))
                    st.write(f"Grounded: {ans.grounded}; unsupported numbers: {ans.unsupported_numbers}")
                if ans.llm_error:
                    st.write(f"LLM error: {ans.llm_error}")
                st.json(ans.facts)


def page_data():
    df = load_data()
    st.title("Data Management")
    notices(df)
    st.subheader("Current data")
    if df.empty:
        st.info("Database is empty.")
    else:
        k = st.columns(4)
        k[0].metric("Transactions", len(df))
        k[1].metric("Accounts", df["account_id"].nunique())
        k[2].metric("From", df["date"].min().strftime("%Y-%m-%d"))
        k[3].metric("To", df["date"].max().strftime("%Y-%m-%d"))
        st.dataframe(df.groupby(["account_id", "transaction_type"]).size().unstack(fill_value=0), width="stretch")
    if cloud_demo():
        st.caption("Database: in-memory SQLite, kept only for your browser session (no file is written; it resets "
                   "when you close the tab).")
    else:
        st.caption(f"Local database file: `{db_path()}` (owner read/write only; excluded from git).")

    st.subheader("Synthetic sample dataset")
    st.write("A seeded, fully fictional 18-month INR dataset (4 accounts: salary savings, emergency savings, credit "
             "card, wallet) is included in `data/sample/`.")
    if st.button("Load / reset synthetic sample (replaces current transactions)"):
        rep = load_sample()
        st.success(f"Loaded {rep.rows_loaded} SYNTHETIC transactions.")
        st.rerun()

    st.subheader("Import your own CSV")
    st.write("Required columns: **date**, **description**, and **amount** (signed: negative = money out) *or* "
             "**debit/credit** (withdrawal/deposit) columns. Optional: transaction_id, merchant, transaction_type, "
             "account_id, category, payment_method. Common bank header names (Txn Date, Narration, Withdrawal Amt…) "
             "are recognised. See docs/DATA_PIPELINE.md.")
    if cloud_demo():
        t1, t2 = st.columns(2)
        t1.download_button("Download CSV template", TEMPLATE_CSV.read_bytes(), "transactions_template.csv", "text/csv")
        t2.download_button("Download messy sample CSV to try the importer", MESSY_CSV.read_bytes(),
                           MESSY_CSV.name, "text/csv")
    else:
        st.download_button("Download CSV template", TEMPLATE_CSV.read_bytes(), "transactions_template.csv", "text/csv")
    max_mb = settings()["ingestion"]["max_upload_mb"]
    if cloud_demo():
        st.warning(UPLOAD_WARNING)
    up = st.file_uploader(wording(
        f"Upload CSV (max {max_mb} MB). The file is processed in memory and stored only in the local database.",
        f"Upload CSV (max {max_mb} MB). The file is processed in memory and kept only for your browser session."),
                          type=["csv"])
    if up is not None:
        try:
            raw = read_csv_safely(up.getvalue(), up.name)
            new, rep = process(raw, up.name, categoriser=active_categoriser())
        except IngestionError as exc:
            st.error(f"Import failed: {exc}")
            return
        a, b, c, d = st.columns(4)
        a.metric("Rows in file", rep.rows_in)
        b.metric("Valid", rep.rows_loaded)
        c.metric("Rejected", rep.rows_rejected)
        d.metric("Duplicates removed", rep.duplicates_removed)
        st.write(f"Detected: {rep.transfers_detected} transfer rows ({rep.transfer_pairs_matched} matched pairs), "
                 f"{rep.refunds_detected} refunds. Column mapping: `{rep.column_mapping}`")
        for w in rep.warnings:
            st.warning(w)
        if rep.errors:
            st.error(f"{len(rep.errors)} row-level errors (rows rejected):")
            st.dataframe(pd.DataFrame(rep.errors), hide_index=True, width="stretch")
        st.write("Preview of processed rows:")
        st.dataframe(new.head(50), hide_index=True, width="stretch")
        mode = st.radio("Import mode", ["append (skip transactions already stored)", "replace all existing transactions"])
        if st.button("Confirm import", type="primary", disabled=rep.rows_loaded == 0):
            n = db.save_transactions(new, "append" if mode.startswith("append") else "replace", filename=up.name,
                                     report=rep, engine=session_engine())
            refresh()
            st.success(f"Imported {n} new transactions.")

    st.subheader("Categoriser")
    if cloud_demo():
        _, meta, label = active_model()
        st.write(f"{label} (held in memory, never written to disk). {json.dumps(meta, indent=2)}")
    elif MODEL_PATH.exists():
        st.write(f"Trained model present. {MODEL_META_PATH.read_text() if MODEL_META_PATH.exists() else ''}")
    else:
        st.write("No trained model; the rule-based baseline is used for uncategorised uploads.")
    st.caption("Evaluation (synthetic data) showed the ML model helps mainly for merchants it has seen before, so "
               "retraining on your own corrected categories is what makes it useful. See evaluation/results/classifier_report.md.")
    if st.button(wording("Retrain categoriser on labelled transactions in the local database",
                         "Retrain categoriser on labelled transactions in your session"), disabled=df.empty):
        try:
            if cloud_demo():  # this session only; never save_model(), never touch models/
                pipe, meta = train_from_dataframe(df, "this browser session")
                st.session_state["_pfa_model"] = (pipe, meta)
            else:
                pipe, meta = train_from_dataframe(df, "local database")
                save_model(pipe, meta)
            st.success(f"Model trained on {meta['n_rows']} rows ({len(meta['categories'])} categories).")
        except ValueError as exc:
            st.error(str(exc))

    st.subheader("Import history")
    st.dataframe(db.import_history(engine=session_engine()), hide_index=True, width="stretch")

    st.subheader("Delete data")
    sure = st.checkbox(wording("I understand this permanently deletes all transactions from the local database",
                               "I understand this deletes all transactions from my session's database"))
    if st.button("Delete all transactions", disabled=not sure):
        db.clear_transactions(engine=session_engine())
        refresh()
        st.success("All transactions deleted.")
        st.rerun()


# ---------------------------------------------------------------- bootstrap
def main():
    st.set_page_config(page_title="Personal Finance Analytics (educational)", page_icon="📊", layout="wide")
    if cloud_demo():
        base_model()  # train the shared read-only categoriser once per server process, at startup
    if load_data().empty and not st.session_state.get("autoloaded"):
        st.session_state["autoloaded"] = True
        if SAMPLE_CSV.exists():
            load_sample()

    with st.sidebar:
        st.markdown("### 📊 Personal Finance Analytics")
        st.caption(wording("Educational tool · not financial advice · local-first",
                           "Educational tool · not financial advice · public demo"))
        if is_synthetic(load_data()):
            st.markdown(":orange-badge[SYNTHETIC DATA]")

    pages = st.navigation([
        st.Page(page_overview, title="Overview", icon="🏠", url_path="overview", default=True),
        st.Page(page_transactions, title="Transactions", icon="📄", url_path="transactions"),
        st.Page(page_spending, title="Spending Analysis", icon="📈", url_path="spending"),
        st.Page(page_budget, title="Budget Tracker", icon="🎯", url_path="budget"),
        st.Page(page_recurring, title="Recurring Expenses", icon="🔁", url_path="recurring"),
        st.Page(page_ai, title="AI Insights", icon="💬", url_path="ai"),
        st.Page(page_data, title="Data Management", icon="🗂️", url_path="data"),
    ])
    pages.run()


if __name__ == "__main__":
    main()
