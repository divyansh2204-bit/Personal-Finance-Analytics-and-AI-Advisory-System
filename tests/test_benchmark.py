"""Runs the 29-question benchmark: app answers vs independent oracle (mode A must fully agree)."""
import benchmark


def test_benchmark_mode_a_all_agree():
    res = benchmark.main()
    assert res["n_questions"] >= 20
    bad = [(r["id"], r["known_answer"], r["mode_A_answer"]) for r in res["rows"] if not r["mode_A_agrees"]]
    assert not bad, bad
    assert all(r["status"] == "NEEDS HUMAN VERIFICATION" for r in res["rows"])
    # mode B (labels stripped) is reported, not required to be perfect; it must still mostly agree
    assert res["mode_B_agreement"] >= 0.8 * res["n_questions"]


def test_oracle_is_independent():
    import inspect

    import oracle
    src = inspect.getsource(oracle)
    assert "import pfa" not in src and "from pfa" not in src
