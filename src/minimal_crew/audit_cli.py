"""CLI: audit one claim, or every sample claim.

    python -m minimal_crew.audit_cli CLM-1001
    python -m minimal_crew.audit_cli --all
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from minimal_crew import claims_store


def _load_local_env() -> None:
    """Load .env / backend/.env when running the CLI outside backend/."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (Path.cwd() / ".env", Path.cwd() / "backend" / ".env", repo_root / "backend" / ".env", repo_root / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)
from minimal_crew.expense_crew import build_expense_crew


def audit_one(claim_id: str) -> dict:
    result = build_expense_crew(claim_id).kickoff()
    verdict = result.pydantic
    if verdict is None:
        raise RuntimeError("the auditor returned no structured verdict")
    return {
        "claim_id": verdict.claim_id,
        "decision": verdict.decision,
        "quoted_policy_clause": verdict.quoted_policy_clause,
        "reason": verdict.reason,
    }


def main(argv: list[str] | None = None) -> int:
    _load_local_env()
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0

    if argv[0] == "--all":
        out = []
        for claim_id in sorted(claims_store.load_claims()):
            verdict = audit_one(claim_id)
            out.append(verdict)
            print(f"{verdict['claim_id']} {verdict['decision']:9s} "
                  f"{verdict['quoted_policy_clause'][:70]}")
        print(json.dumps(out, indent=2))
        return 0

    print(json.dumps(audit_one(argv[0]), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))