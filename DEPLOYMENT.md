# Streamlit Community Cloud deployment

This branch, `streamlit-cloud-demo`, runs the same app as `main` as a free public demo on Streamlit Community Cloud. The analytics, ingestion, categorisation, grounding and assistant code in `src/pfa/` is unchanged. All 7 pages and all buttons work. The differences are in `app.py`, behind one switch.

## Streamlit Cloud settings

| Setting | Value |
|---|---|
| Repository | `divyansh2204-bit/Personal-Finance-Analytics-and-AI-Advisory-System` |
| Branch | `streamlit-cloud-demo` |
| Main file path | `app.py` |
| Python version (Advanced settings) | 3.12 |
| Secrets | none needed |

Cloud installs `requirements.txt` from the repo root. It holds only the runtime packages, pinned to the tested versions. Test tools are in `requirements-dev.txt`. There is no `runtime.txt`; choose Python 3.12 in the Cloud UI.

## The `PFA_CLOUD_DEMO` switch

`app.py` reads the environment variable `PFA_CLOUD_DEMO` in one function, `cloud_demo()`.

- **Unset or `1` (default on this branch): cloud demo mode**, described below.
- **`0`: the original local behaviour**: shared file database at `data/finance.db` (or `PFA_DB_PATH`), optional local Ollama, model saved to `models/`, original wording.

```bash
.venv/bin/streamlit run app.py                    # cloud demo mode
PFA_CLOUD_DEMO=0 .venv/bin/streamlit run app.py   # original local app
```

## What differs in cloud demo mode

| Area | Local version (`PFA_CLOUD_DEMO=0`) | Cloud demo |
|---|---|---|
| Database | One SQLite file shared by everyone using the app | **Each browser session gets its own in-memory SQLite database**, seeded with the synthetic sample and example budgets on first use. No database file is written. |
| Caching | `st.cache_data` (global across sessions) | Cached per session in `st.session_state`; a change clears only that session's cache |
| Your changes (budgets, category edits, imports, deletes) | Saved in the file, visible to every user of that install | Visible only in your session; gone when the tab is closed |
| Categoriser | Loads `models/category_classifier.joblib` if present, else rules | **Trained once at startup** in memory from the synthetic sample (same method as `scripts/train_classifier.py`), shared read-only. Strategy and confidence come from `configs/settings.toml` (`ml`, 0.60). |
| Retrain categoriser | Saves the model to `models/` | Keeps the retrained model in your session only; nothing is written to `models/` |
| AI Insights | Optional local Ollama phrasing behind the grounding check | **Deterministic answers only.** Ollama is never contacted and the LLM toggle is disabled. |
| Upload | CSV stored in the local database | Same importer; a warning asks visitors not to upload real bank statements. Data stays in the session's in-memory database; the bytes are never written to disk. A "messy sample CSV" download is offered for trying the importer. |
| Wording | "stored locally" | "kept only for your browser session"; a banner on every page links to the repository |

The educational disclaimer and the SYNTHETIC DATA notices are unchanged.

`.streamlit/config.toml` no longer sets `server.address = "localhost"`, so Cloud can serve the app. Telemetry stays off, and the upload limit (10 MB) and XSRF protection are unchanged.

## Limits

- A Cloud app sleeps after inactivity and restarts on redeploy. Sessions always start from the synthetic sample, so nothing persistent is lost.
- The in-memory database lives in server memory for the session's lifetime. Uploads are capped at 10 MB and 200,000 rows by `configs/settings.toml`.
- The startup model is trained on synthetic data. Its evaluation is in `evaluation/results/classifier_report.md`.

## Tests

```bash
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest                       # cloud mode (default)
PFA_CLOUD_DEMO=0 .venv/bin/python -m pytest      # local mode
```

`tests/test_cloud_demo.py` runs two AppTest sessions side by side. It checks that:

- both sessions start with the full sample
- budget saves, category edits, "Delete all", CSV imports and retraining in one session do not reach the other
- every page renders
- the AI page never asks for an LLM client
- no database or model file is written
- the in-memory results are identical to the original file-database path
