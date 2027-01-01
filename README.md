# Invoice-Checking Agent

A small tool-using AI agent that checks supplier invoices against purchase
orders — built following agent course material, with code-enforced guardrails.

## How it works
Loop (max 8 rounds): the model chooses the next tool, code runs it.
Tools: `read_invoice` → `find_order` → `compare` → `create_draft` (amounts
match) or `send_to_clerk` (mismatch/uncertainty). Every step is logged.

## Guardrails (enforced in code, not just the prompt)
- Unknown tool or unmet precondition → sent to a clerk, never executed.
- `create_draft` is blocked unless amounts were compared and match — the
  model cannot force a draft on a mismatched invoice.
- Round limit stops runaway loops; unknown invoices go to a clerk.
- **Human approval:** the agent never pays or posts. A draft needs a clerk's
  explicit "yes"; mismatches cannot be approved through the draft path.

## Run
```bash
python demo.py          # INV-1 $900 matches -> draft; INV-2 $2900 vs $2400 -> clerk
python -m pytest -q     # tests
```
Optional Groq: set `GROQ_API_KEY` in your environment (never commit it).
Without a key, or on any API failure, a deterministic fallback chooser runs —
same guardrails either way. Sample data is fictional.

## Limits
In-memory fictional records, no database/auth/payment integration. Production
would need persistent storage, real invoice ingestion, audit log storage,
role-based clerk approval, and an evaluation set for model choices.
