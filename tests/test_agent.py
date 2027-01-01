from app.agent import run_agent, clerk_decision, choose_tool

def test_matching_invoice_creates_draft():
    r = run_agent("INV-1"); assert r.result.startswith("Draft created")
    assert [e["tool"] for e in r.log] == ["read_invoice","find_order","compare","create_draft"]
def test_mismatch_goes_to_clerk():
    r = run_agent("INV-2"); assert "clerk" in r.result and r.memory["amounts_match"] is False
def test_unknown_invoice_goes_to_clerk():
    assert "clerk" in run_agent("INV-99").result
def test_human_approval_gate():
    assert "Approved" in clerk_decision(run_agent("INV-1"), "yes")
    assert "Not approved" in clerk_decision(run_agent("INV-1"), "no")
    assert "Not approved" in clerk_decision(run_agent("INV-2"), "yes")  # no draft to approve
def test_bad_model_choice_falls_back_to_clerk():
    assert choose_tool({"invoice_id":"INV-1"}, chooser=lambda m: "pay_now") == "send_to_clerk"
    assert choose_tool({"invoice_id":"INV-1"}, chooser=lambda m: "compare") == "send_to_clerk"  # precondition
def test_model_cannot_force_draft_on_mismatch():
    m = {"invoice_id":"INV-2","invoice":{},"order_amount":2400,"amounts_match":False}
    assert choose_tool(m, chooser=lambda _: "create_draft") == "send_to_clerk"
def test_round_limit_stops():
    r = run_agent("INV-1", chooser=lambda m: "read_invoice", max_rounds=3)
    assert "too many rounds" in r.result and len(r.log) == 4
def test_log_records_every_step():
    assert all("round" in e and "tool" in e for e in run_agent("INV-1").log)
