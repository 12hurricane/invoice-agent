"""Invoice-checking agent: model chooses tools, code enforces guardrails.

The agent never pays. It creates a draft for a human clerk to approve,
or sends mismatches/uncertainty to the clerk. Every step is logged.
Groq is optional: without a key (or on any API failure) a deterministic
fallback chooser runs, so the system works offline and in tests.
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

TOOLS = {"read_invoice": read_invoice, "find_order": find_order, "compare": compare,
         "create_draft": create_draft, "send_to_clerk": send_to_clerk}
# Preconditions: a tool may only run when its required memory key exists.
NEEDS = {"read_invoice": "invoice_id", "find_order": "invoice", "compare": "order_amount",
         "create_draft": "amounts_match", "send_to_clerk": "invoice_id"}

INSTRUCTIONS = """You are an agent that checks supplier invoices.
Choose the next tool. Reply with the tool's name and nothing else.
Tools:
read_invoice - use first, when you do not have the invoice yet
find_order - use when you have the invoice but not the order amount
compare - use when you have both, but do not know if the amounts match
create_draft - use only when amounts_match is true
send_to_clerk - use when amounts_match is false, or when you are not sure"""

def fallback_choice(m: dict) -> str:
    if "invoice" not in m: return "read_invoice"
    if "order_amount" not in m: return "find_order"
    if "amounts_match" not in m: return "compare"
    return "create_draft" if m["amounts_match"] else "send_to_clerk"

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

def choose_tool(memory: dict, chooser=None) -> str:
    """Guardrail: reject unknown tools, unmet preconditions, and unsafe drafts."""
    choice = (chooser or ask_groq)(memory) or fallback_choice(memory)
    if choice not in TOOLS or NEEDS[choice] not in memory:
        return "send_to_clerk"  # safe option: ask a person
    if choice == "create_draft" and memory.get("amounts_match") is not True:
        return "send_to_clerk"  # never draft a mismatched/unchecked invoice
    return choice

@dataclass
class Run:
    invoice_id: str
    memory: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    @property
    def result(self): return self.memory.get("result")

def run_agent(invoice_id: str, chooser=None, max_rounds: int = MAX_ROUNDS) -> Run:
    run = Run(invoice_id, memory={"invoice_id": invoice_id})
    if invoice_id not in INVOICES:
        run.memory["result"] = "Sent to a clerk. Unknown invoice."
        run.log.append({"round": 0, "tool": "send_to_clerk", "reason": "unknown invoice"})
        return run
    for n in range(1, max_rounds + 1):
        tool = choose_tool(run.memory, chooser)
        TOOLS[tool](run.memory)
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
