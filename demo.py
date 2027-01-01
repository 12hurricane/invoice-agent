import os

from app.agent import run_agent, clerk_decision

# With RAG_BASE_URL set (HR Policy RAG running), each run also does a
# cited check_policy step; without it, the original offline flow runs.
for inv in ("INV-1", "INV-2"):
    r = run_agent(inv)
    print(inv, [e["tool"] for e in r.log], "->", r.result)
    pc = r.memory.get("policy_check")
    if pc:
        print("   policy grounded:", pc["grounded"], "|", pc["answer"][:160])
        for c in pc["citations"]:
            print(f"   cite: {c['document_title']} v{c['version']}, {c['section']}")
        if pc["error"]:
            print("   policy error:", pc["error"])
print(clerk_decision(run_agent("INV-1"), "yes"))
print(clerk_decision(run_agent("INV-2"), "yes"))  # mismatch: cannot approve
if not os.environ.get("RAG_BASE_URL"):
    print("\nTip: start hr-policy-rag-assistant, then run:")
    print("  RAG_BASE_URL=http://127.0.0.1:8000 python demo.py")
