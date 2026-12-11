import json
from pathlib import Path
import pytest
from stock_agent.agent import answer, is_grounded, ANSWERED, CLARIFY, HANDOFF, MAX_STEPS
from stock_agent.llm import MockLLM, GroqLLM
from stock_agent.tools import load_csv, check_stock, get_price, order_status

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def data():
    return {"inventory": load_csv(ROOT / "data" / "inventory.csv"),
            "orders": load_csv(ROOT / "data" / "orders.csv")}


def ask(q, llm, data, tmp_path):
    return answer(q, llm, data, tmp_path / "log.jsonl")


# ---- tools ----
def test_stock_found(data):
    r = check_stock("mild steel pipe 25mm", data["inventory"])
    assert r["status"] == "found" and r["stock"] == 120


def test_stock_typo_is_ambiguous_not_guessed(data):
    assert check_stock("stel pipe 40mm", data["inventory"])["status"] == "ambiguous"


def test_stock_nonsense_not_found(data):
    assert check_stock("quantum flux capacitor", data["inventory"])["status"] == "not_found"


def test_price_found(data):
    assert get_price("stainless steel sheet 2mm", data["inventory"])["price"] == 3150.0


def test_order_lookup(data):
    assert order_status("po-1003", data["orders"])["order_status"] == "DELAYED"
    assert order_status("PO-9999", data["orders"])["status"] == "not_found"


# ---- agent with the deterministic mock model ----
def test_stock_question_answered(data, tmp_path):
    r = ask("how many mild steel pipe 25mm in stock?", MockLLM(), data, tmp_path)
    assert r["status"] == ANSWERED and "120" in r["reply"]


def test_price_question_answered(data, tmp_path):
    r = ask("what is the price of hex bolt m10", MockLLM(), data, tmp_path)
    assert r["status"] == ANSWERED and "12" in r["reply"]


def test_order_question_answered(data, tmp_path):
    r = ask("status of PO-1001?", MockLLM(), data, tmp_path)
    assert r["status"] == ANSWERED and "DISPATCHED" in r["reply"]


def test_unknown_item_goes_to_human(data, tmp_path):
    assert ask("stock of quantum flux capacitor", MockLLM(), data, tmp_path)["status"] == HANDOFF


def test_typo_asks_customer_to_confirm(data, tmp_path):
    r = ask("stock of stel pipe 40mm", MockLLM(), data, tmp_path)
    assert r["status"] == CLARIFY and "mild steel pipe 40mm" in r["reply"]


def test_vague_question_clarifies(data, tmp_path):
    assert ask("hello", MockLLM(), data, tmp_path)["status"] == CLARIFY


# ---- guardrails: a misbehaving model must not reach the customer ----
class Scripted:
    def __init__(self, *decisions):
        self.d = list(decisions)

    def decide(self, history):
        return self.d.pop(0) if len(self.d) > 1 else self.d[0]


def test_invented_number_is_blocked(data, tmp_path):
    llm = Scripted({"tool": "check_stock", "args": {"item_name": "mild steel pipe 25mm"}},
                   {"final": "We have 9999 pcs in stock!"})
    r = ask("stock of mild steel pipe 25mm", llm, data, tmp_path)
    assert r["status"] == HANDOFF and r["reason"] == "ungrounded_numbers" and "9999" not in r["reply"]


def test_unknown_tool_is_blocked(data, tmp_path):
    r = ask("hi", Scripted({"tool": "delete_everything", "args": {"x": "1"}}), data, tmp_path)
    assert r["status"] == HANDOFF and r["reason"].startswith("unknown_tool")


def test_missing_args_blocked(data, tmp_path):
    r = ask("hi", Scripted({"tool": "check_stock", "args": {}}), data, tmp_path)
    assert r["status"] == HANDOFF and r["reason"].startswith("bad_args")


def test_endless_tool_loop_stops(data, tmp_path):
    llm = Scripted({"tool": "check_stock", "args": {"item_name": "hex bolt m10"}})
    r = ask("stock of hex bolt m10", llm, data, tmp_path)
    assert r["status"] == HANDOFF and r["reason"] == "max_steps" and r["steps"] == MAX_STEPS


def test_model_crash_goes_to_human(data, tmp_path):
    class Boom:
        def decide(self, h):
            raise TimeoutError("api down")
    r = ask("stock of hex bolt m10", Boom(), data, tmp_path)
    assert r["status"] == HANDOFF and "TimeoutError" in r["reason"]


def test_every_call_is_logged(data, tmp_path):
    ask("how many hex bolt m10 in stock", MockLLM(), data, tmp_path)
    lines = (tmp_path / "log.jsonl").read_text().strip().splitlines()
    assert len(lines) >= 3 and all(json.loads(l)["question"] for l in lines)


def test_grounding_handles_commas():
    results = [{"content": {"price": 3150.0}}]
    assert is_grounded("Rs 3,150 per pcs", "price?", results)
    assert not is_grounded("Rs 3,500 per pcs", "price?", results)


# ---- real-model adapter, with the HTTP call faked (no key, no network) ----
class FakeResp:
    def __init__(self, content):
        self._c = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self._c}}]}


def test_groq_adapter_parses_tool_call(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    llm = GroqLLM(post=lambda *a, **k: FakeResp('{"tool": "check_stock", "args": {"item_name": "hex bolt m10"}}'))
    assert llm.decide([{"role": "user", "content": "q"}])["tool"] == "check_stock"


def test_groq_adapter_rejects_garbage(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    llm = GroqLLM(post=lambda *a, **k: FakeResp('{"hello": 1}'))
    with pytest.raises(ValueError):
        llm.decide([{"role": "user", "content": "q"}])


def test_groq_adapter_needs_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GroqLLM(post=lambda *a, **k: None).decide([{"role": "user", "content": "q"}])
