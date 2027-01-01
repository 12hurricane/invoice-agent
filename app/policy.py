"""Policy check via the HR Policy RAG Assistant (separate repo/service).

The invoice agent does not embed policy text. It asks the RAG service
(POST {RAG_BASE_URL}/ask) and keeps the cited answer in memory, so a
clerk can see *which* policy, section and version backed the decision.
If the RAG is unreachable or cannot ground an answer in the current
policies, the check fails closed: no draft, send to a clerk.
"""
from __future__ import annotations

import os

POLICY_QUESTION = (
    "What are the expense approval limits, receipt requirements, "
    "and who can approve an expense claim?"
)


class RagPolicyClient:
    """HTTP client for hr-policy-rag-assistant's POST /ask endpoint."""

    def __init__(self, base_url: str | None = None, role: str = "manager",
                 timeout: float = 5.0) -> None:
        self.base_url = (base_url or os.environ.get(
            "RAG_BASE_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.role = role
        self.timeout = timeout

    def check(self, invoice: dict, amounts_match: bool) -> dict:
        """Return {grounded, answer, citations, query_log_id, error}.

        Never raises: any transport/HTTP/parse failure is reported as
        grounded=False so the agent routes the invoice to a clerk.
        """
        try:
            import requests
            r = requests.post(
                f"{self.base_url}/ask",
                json={"question": POLICY_QUESTION, "role": self.role, "top_k": 4},
                timeout=self.timeout)
            if r.status_code != 200:
                return _failed(f"RAG replied HTTP {r.status_code}")
            data = r.json()
        except Exception as exc:  # unreachable, timeout, bad JSON, ...
            return _failed(f"RAG unreachable: {type(exc).__name__}")
        citations = [{
            "document_title": c.get("document_title"),
            "section": c.get("section"),
            "version": c.get("version"),
            "excerpt": c.get("excerpt"),
            "score": c.get("score"),
        } for c in data.get("citations", [])]
        grounded = bool(data.get("grounded")) and bool(citations)
        return {
            "grounded": grounded,
            "question": POLICY_QUESTION,
            "answer": data.get("answer", ""),
            "citations": citations,
            "query_log_id": data.get("query_log_id"),
            "error": None if grounded else "No grounded policy citation returned",
        }


def _failed(error: str) -> dict:
    return {"grounded": False, "question": POLICY_QUESTION, "answer": "",
            "citations": [], "query_log_id": None, "error": error}


def policy_client_from_env() -> RagPolicyClient | None:
    """Policy checking is on only when RAG_BASE_URL is configured."""
    return RagPolicyClient() if os.environ.get("RAG_BASE_URL") else None
