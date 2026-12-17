"""The auditor's tool belt: two read-only tools, and nothing else.

The spec card grants exactly two tools and forbids modifying ledgers, approving
payouts, and contacting employees. That is enforced by omission — no tool here can do
any of those things — rather than by asking the model to behave.
"""

from __future__ import annotations

import json

from crewai.tools import tool

from minimal_crew import claims_store


@tool("read_claims_policy")
def read_claims_policy() -> str:
    """Read the company expense claims policy in full.

    Returns every clause with its id. The ids (P-1.1, P-3.3, …) are the only valid
    citation keys, and the clause text is what must be quoted in a decision.
    Call this before deciding anything: it is the source of the rules.
    """
    return claims_store.policy_text()


@tool("view_receipt_metadata")
def view_receipt_metadata(receipt_id: str) -> str:
    """Look up the stored metadata for one receipt by its receipt id.

    Use this to verify what a claim asserts about its own receipts — whether the
    receipt is itemized, its vendor, its date and its stored total — against an
    independent record rather than trusting the claim's description.
    """
    receipt = claims_store.find_receipt(receipt_id)
    if receipt is None:
        return json.dumps({
            "found": False,
            "receipt_id": receipt_id,
            "message": "No receipt with that id is on file.",
        })
    return json.dumps({"found": True, **receipt})


AUDITOR_TOOLS = [read_claims_policy, view_receipt_metadata]