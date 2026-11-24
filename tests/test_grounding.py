"""AI answer grounding: the checker, the fallback behaviour, and the local-only LLM client."""
import pytest

from pfa import assistant as S
from pfa.config import SAMPLE_CSV, default_budgets
from pfa.grounding import check_grounding, extract_numbers
from pfa.ingestion import load_csv
from pfa.llm import OllamaClient


@pytest.fixture(scope="module")
def data():
    df, _ = load_csv(SAMPLE_CSV, SAMPLE_CSV.name)
    return df, default_budgets()


class FakeLLM:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, 0

    def chat(self, system, user, temperature=0.0, json_mode=False):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.reply(user) if callable(self.reply) else self.reply


def test_extract_numbers_formats():
    assert extract_numbers("₹1,23,456.50 and 12.5% and ₹1.2 lakh, 3k, TXN-000123") == [123456.5, 12.5, 120000.0, 3000.0]


def test_checker_accepts_rounding_rejects_invention():
    facts = {"amount": 3810.96, "pct": 37.89, "month": "2026-06"}
    assert check_grounding("₹3,811 (37.9%) in June 2026", facts).ok
    assert check_grounding("about ₹3,810.96", facts).ok
    r = check_grounding("₹4,000 and 50%", facts)
    assert not r.ok and r.unsupported == [4000.0, 50.0]


def test_invented_number_falls_back_to_deterministic(data):
    df, b = data
    llm = FakeLLM("You spent ₹99,999 on food last month.")
    a = S.ask(df, "How much did I spend on food last month?", b, llm)
    assert llm.calls == 1
    assert a.grounded is False and 99999.0 in a.unsupported_numbers
    assert a.text == a.deterministic_text and a.source.startswith("deterministic (LLM answer failed")


def test_grounded_llm_answer_is_used(data):
    df, b = data
    det = S.ask(df, "How much did I spend on food last month?", b, None).facts["net_spending_display"]
    llm = FakeLLM(f"Last month your Food & Dining spending was {det}.")
    a = S.ask(df, "How much did I spend on food last month?", b, llm)
    assert a.grounded is True and a.source == "llm" and det in a.text


def test_llm_error_keeps_deterministic_answer(data):
    df, b = data
    a = S.ask(df, "Summarise my monthly cash flow.", b, FakeLLM(exc=RuntimeError("connection refused")))
    assert a.source == "deterministic" and a.llm_error and a.text == a.deterministic_text


def test_out_of_scope_not_sent_to_llm(data):
    df, b = data
    llm = FakeLLM("₹1")
    a = S.ask(df, "How much will I spend next year?", b, llm)
    assert llm.calls == 0 and a.source == "deterministic (out of scope for LLM)" and "does not forecast" in a.text


def test_llm_receives_only_aggregated_facts(data):
    df, b = data
    seen = {}

    def reply(user):
        seen["user"] = user
        return "ok"

    S.ask(df, "What are my recurring expenses?", b, FakeLLM(reply))
    assert "TXN-" not in seen["user"] and "UPI/DR" not in seen["user"]


@pytest.mark.parametrize("q", S.EXAMPLE_QUESTIONS + ["What was my income in July 2025?", "Which category decreased the most?",
                                                     "Is my spending trending up?", "How much did I spend in total in 2025?"])
def test_deterministic_answers_are_self_grounded(data, q):
    df, b = data
    a = S.ask(df, q, b, None)
    assert a.intent != "unknown"
    g = check_grounding(a.deterministic_text, a.facts, q)
    assert g.ok, (q, g.unsupported)


def test_non_local_llm_host_refused():
    with pytest.raises(ValueError):
        OllamaClient(host="https://api.example.com")
    OllamaClient(host="http://127.0.0.1:11434")  # allowed
