from app.agent import run_agent, clerk_decision
for inv in ("INV-1", "INV-2"):
    r = run_agent(inv)
    print(inv, [e["tool"] for e in r.log], "->", r.result)
print(clerk_decision(run_agent("INV-1"), "yes"))
print(clerk_decision(run_agent("INV-2"), "yes"))  # mismatch: cannot approve
