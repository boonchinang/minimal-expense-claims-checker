"""Read-only access to the sample claims and the claims policy.

The store is deliberately read-only: the auditor may inspect claims, receipts and the
policy, but nothing here can alter a claim, a ledger, or a payment.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_CLAIM_FILE = re.compile(r"^claim_\d+\.json$")


def _candidate_dirs() -> list[Path]:
    """Locations the data directory can live in.

    Locally this module sits in repo/src/minimal_crew/, so data/ is two levels up; in
    the deployed image both src/ and data/ land directly under /app.
    """
    here = Path(__file__).resolve()
    return [
        here.parents[2] / "data",  # repo/src/minimal_crew -> repo/data
        here.parents[1] / "data",  # /app/src/minimal_crew -> /app/data
        here.parent / "data",
    ]


def data_dir() -> Path:
    for candidate in _candidate_dirs():
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "No data/ directory found. Looked in: "
        + ", ".join(str(c) for c in _candidate_dirs())
    )


@lru_cache(maxsize=1)
def load_claims() -> dict[str, dict[str, Any]]:
    """All sample claims keyed by claim_id, read once per process."""
    claims: dict[str, dict[str, Any]] = {}
    directory = data_dir()
    for path in sorted(directory.glob("claim_*.json")):
        if not _CLAIM_FILE.match(path.name):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        claims[str(record["claim_id"])] = record
    if not claims:
        raise FileNotFoundError(f"No claim_*.json files in {directory}")
    return claims


def get_claim(claim_id: str) -> dict[str, Any] | None:
    return load_claims().get(claim_id.strip())


def policy_text() -> str:
    return (data_dir() / "policy.md").read_text(encoding="utf-8")


def find_receipt(receipt_id: str) -> dict[str, Any] | None:
    """Receipt metadata straight from the claims store.

    This is the independent source of truth the auditor checks a claim's own
    description against — what the claim says about a receipt is not evidence.
    """
    target = receipt_id.strip()
    for claim in load_claims().values():
        for receipt in claim.get("receipts", []):
            if str(receipt.get("receipt_id", "")).strip() == target:
                return {
                    **receipt,
                    "claim_id": claim.get("claim_id"),
                    "submitted_by": claim.get("employee"),
                }
    return None


def normalise(text: str) -> str:
    """Collapse whitespace so a quote can be matched against the policy reliably."""
    return re.sub(r"\s+", " ", text or "").strip()


def clause_ids() -> set[str]:
    return set(re.findall(r"^(P-\d+\.\d+)", policy_text(), flags=re.MULTILINE))