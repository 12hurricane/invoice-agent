"""Invoice-checking agent: model chooses tools, code enforces guardrails.

The agent never pays. It creates a draft for a human clerk to approve,
or sends mismatches/uncertainty to the clerk. Every step is logged.
Groq is optional: without a key (or on any API failure) a deterministic
fallback chooser runs, so the system works offline and in tests.

Policy check (optional, on when RAG_BASE_URL is set or a client is
passed): after comparing amounts, the check_policy tool queries the
HR Policy RAG Assistant and stores its cited answer in memory. A draft
then requires a grounded, cited policy answer - if the RAG is down or
cannot cite a current policy, the invoice goes to a clerk instead.
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass, field

INVOICES = {
    "INV-1": {"supplier": "Paper Co", "amount": 900, "order": "PO-1001"},
    "INV-2": {"supplier": "Bright Lights Ltd", "amount": 2900, "order": "PO-1002"},
}
ORDERS = {"PO-1001": 900, "PO-1002": 2400}
MAX_ROUNDS = 8

# --- Tools: each reads/writes shared memory, nothing else ---
def read_invoice(m): m["invoice"] = INVOICES[m["invoice_id"]]
def find_order(m): m["order_amount"] = ORDERS[m["invoice"]["order"]]
def compare(m): m["amounts_match"] = m["invoice"]["amount"] == m["order_amount"]
def create_draft(m): m["result"] = "Draft created. Waiting for a clerk to approve it."
def send_to_clerk(m): m["result"] = "Sent to a clerk. The amounts need checking."

def make_tools(policy_client=None):
    """Tool table for one run; check_policy closes over the RAG client."""
    def check_policy(m):
        try:
            m["policy_check"] = policy_client.check(m["invoice"], m["amounts_match"])
        except Exception as exc:  # a broken client must fail closed, not crash
            m["policy_check"] = {"grounded": False, "answer": "", "citations": [],
                                 "error": f"Policy client failed: {type(exc).__name__}"}
    return {"read_invoice": read_invoice, "find_order": find_order, "compare": compare,
            "check_policy": check_policy,
            "create_draft": create_draft, "send_to_clerk": send_to_clerk}

TOOLS = make_tools()
# Preconditions: a tool may only run when its required memory key exists.
NEEDS = {"read_invoice": "invoice_id", "find_order": "invoice", "compare": "order_amount",
         "check_policy": "amounts_match",
         "create_draft": "amounts_match", "send_to_clerk": "invoice_id"}

def _policy_ok(m) -> bool:
    pc = m.get("policy_check") or {}
    return bool(pc.get("grounded")) and bool(pc.get("citations"))

INSTRUCTIONS = """You are an agent that checks supplier invoices.
Choose the next tool. Reply with the tool's name and nothing else.
Tools:
read_invoice - use first, when you do not have the invoice yet
find_order - use when you have the invoice but not the order amount
compare - use when you have both, but do not know if the amounts match
check_policy - use after compare, before deciding, when policy checking is on
create_draft - use only when amounts_match is true and policy_check is grounded with citations
send_to_clerk - use when amounts_match is false, or when you are not sure"""

def fallback_choice(m: dict, policy_required: bool = False) -> str:
    if "invoice" not in m: return "read_invoice"
    if "order_amount" not in m: return "find_order"
    if "amounts_match" not in m: return "compare"
    if policy_required and "policy_check" not in m: return "check_policy"
    if not m["amounts_match"]: return "send_to_clerk"
    if policy_required and not _policy_ok(m): return "send_to_clerk"
    return "create_draft"

def ask_groq(memory: dict) -> str | None:
    """Optional LLM choice. Key from env only, never hardcoded. None on any failure."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key.startswith("gsk_"):
        return None
    try:
        import requests
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json={"model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
                  "messages": [{"role": "system", "content": INSTRUCTIONS},
                               {"role": "user", "content": "What you know so far: " + json.dumps(memory)}],
                  "temperature": 0, "reasoning_effort": "low", "max_completion_tokens": 100},
            timeout=30)
        if r.status_code == 200:
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None
    return None

def choose_tool(memory: dict, chooser=None, policy_required: bool = False) -> str:
    """Guardrail: reject unknown tools, unmet preconditions, and unsafe drafts."""
    choice = (chooser or ask_groq)(memory) or fallback_choice(memory, policy_required)
    if choice not in TOOLS or NEEDS[choice] not in memory:
        return "send_to_clerk"  # safe option: ask a person
    if choice == "check_policy" and not policy_required:
        return "send_to_clerk"  # no RAG configured: do not pretend to check
    if choice == "create_draft" and memory.get("amounts_match") is not True:
        return "send_to_clerk"  # never draft a mismatched/unchecked invoice
    if choice == "create_draft" and policy_required and not _policy_ok(memory):
        return "send_to_clerk"  # never draft without a grounded policy citation
    return choice

@dataclass
class Run:
    invoice_id: str
    memory: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    @property
    def result(self): return self.memory.get("result")

def run_agent(invoice_id: str, chooser=None, max_rounds: int = MAX_ROUNDS,
              policy_client=None) -> Run:
    if policy_client is None:
        from .policy import policy_client_from_env
        policy_client = policy_client_from_env()
    tools = make_tools(policy_client)
    run = Run(invoice_id, memory={"invoice_id": invoice_id})
    if invoice_id not in INVOICES:
        run.memory["result"] = "Sent to a clerk. Unknown invoice."
        run.log.append({"round": 0, "tool": "send_to_clerk", "reason": "unknown invoice"})
        return run
    for n in range(1, max_rounds + 1):
        tool = choose_tool(run.memory, chooser,
                           policy_required=policy_client is not None)
        tools[tool](run.memory)
        run.log.append({"round": n, "tool": tool})
        if "result" in run.memory:
            return run
    run.memory["result"] = "Stopped: too many rounds. A person should look at this."
    run.log.append({"round": max_rounds, "tool": "stop", "reason": "round limit"})
    return run

def clerk_decision(run: Run, clerk_says: str) -> str:
    """Human approval gate: only a draft can be approved; agent never posts/pays."""
    is_draft = (run.result or "").startswith("Draft created")
    if is_draft and clerk_says.strip().lower() == "yes":
        return "Approved by a person. The invoice can now be posted."
    return "Not approved. The invoice will not be posted."
