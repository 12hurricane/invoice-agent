"""check_policy integration: invoice agent <-> HR Policy RAG (fake client)."""
from app.agent import run_agent, choose_tool
from app.policy import RagPolicyClient

CITATION = {"document_title": "Expenses Policy", "section": "Approval Limits",
            "version": 1, "excerpt": "Managers can approve expenses up to PKR 50,000.",
            "score": 0.42}


class FakeRag:
    def __init__(self, grounded=True):
        self.grounded, self.calls = grounded, []

    def check(self, invoice, amounts_match):
        self.calls.append((invoice, amounts_match))
        return {"grounded": self.grounded,
                "answer": "Managers can approve up to PKR 50,000. [1]" if self.grounded else "",
                "citations": [CITATION] if self.grounded else [],
                "query_log_id": "q1", "error": None if self.grounded else "not found"}


def test_grounded_policy_allows_draft_with_citation():
    rag = FakeRag()
    r = run_agent("INV-1", policy_client=rag)
    assert [e["tool"] for e in r.log] == [
        "read_invoice", "find_order", "compare", "check_policy", "create_draft"]
    assert r.result.startswith("Draft created")
    assert r.memory["policy_check"]["citations"][0]["document_title"] == "Expenses Policy"
    assert rag.calls and rag.calls[0][1] is True


def test_ungrounded_policy_blocks_draft_even_when_amounts_match():
    r = run_agent("INV-1", policy_client=FakeRag(grounded=False))
    assert "clerk" in r.result and not r.result.startswith("Draft")


def test_mismatch_still_checks_policy_then_goes_to_clerk():
    r = run_agent("INV-2", policy_client=FakeRag())
    assert [e["tool"] for e in r.log][-2:] == ["check_policy", "send_to_clerk"]
    assert r.memory["policy_check"]["grounded"] is True  # citation kept for clerk


def test_broken_policy_client_fails_closed():
    class Broken:
        def check(self, invoice, amounts_match):
            raise ConnectionError("down")
    r = run_agent("INV-1", policy_client=Broken())
    assert "clerk" in r.result and r.memory["policy_check"]["grounded"] is False


def test_model_cannot_skip_policy_check_to_draft():
    m = {"invoice_id": "INV-1", "invoice": {}, "order_amount": 900, "amounts_match": True}
    assert choose_tool(m, chooser=lambda _: "create_draft",
                       policy_required=True) == "send_to_clerk"
    # ...and cannot invoke check_policy when no RAG is configured
    assert choose_tool(m, chooser=lambda _: "check_policy") == "send_to_clerk"


def test_http_client_parses_cited_answer(monkeypatch):
    import requests

    class Resp:
        status_code = 200
        def json(self):
            return {"grounded": True, "answer": "Up to PKR 50,000. [1]",
                    "citations": [CITATION], "query_log_id": "q9"}
    seen = {}
    def fake_post(url, json, timeout):
        seen.update(url=url, json=json)
        return Resp()
    monkeypatch.setattr(requests, "post", fake_post)
    out = RagPolicyClient("http://rag:8000/").check({"amount": 900}, True)
    assert seen["url"] == "http://rag:8000/ask" and seen["json"]["role"] == "manager"
    assert out["grounded"] and out["citations"][0]["section"] == "Approval Limits"


def test_http_client_unreachable_fails_closed(monkeypatch):
    import requests
    def boom(*a, **k):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(requests, "post", boom)
    out = RagPolicyClient("http://127.0.0.1:9").check({}, True)
    assert out["grounded"] is False and out["citations"] == [] and out["error"]
