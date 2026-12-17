"""FastAPI app: serve the Expense Policy Checker page and stream one audit over SSE.

Expense-only extraction from minimal-crew: the topic crew (/api/run, /api/config
topic agents, the Minimal Crew frontend section) was removed entirely.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# The expense crew lives in src/minimal_crew (packaged for the CLI). Put it on the
# path so the same code serves both the command line and the web app.
#
# Two layouts exist: locally main.py sits in backend/ next to a sibling src/
# (repo/backend/main.py + repo/src), while the image copies backend/* to /app and
# src/ alongside it (so /app/main.py + /app/src). Try both.
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE / "src", _HERE.parent / "src"):
    if (_candidate / "minimal_crew").is_dir():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

import crew_runner  # noqa: E402

app = FastAPI(title="Expense Policy Checker", version="0.1.0")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class Health(BaseModel):
    status: str
    llm_configured: bool
    busy: bool


class Config(BaseModel):
    model: str
    process: str
    busy: bool


def _llm_configured() -> bool:
    return bool(
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )


def _model_name() -> str:
    return os.getenv("LLM_MODEL") or os.getenv("ANTHROPIC_MODEL") or "unset"


@app.get("/health", response_model=Health)
def health() -> Health:
    """Readiness probe — must stay dependency-free and fast."""
    return Health(
        status="ok",
        llm_configured=_llm_configured(),
        busy=crew_runner.is_busy(),
    )


@app.get("/api/config", response_model=Config)
def config() -> Config:
    return Config(
        model=_model_name(),
        process="sequential",
        busy=crew_runner.is_busy(),
    )


def _sse(event: crew_runner.Event) -> str:
    payload = json.dumps(event.as_dict(), ensure_ascii=False)
    return f"event: {event.kind}\ndata: {payload}\n\n"


class ClaimSummary(BaseModel):
    claim_id: str
    employee: str
    submitted: str
    total: float
    currency: str
    line_item_count: int
    narrative: str


class ClaimList(BaseModel):
    claims: list[ClaimSummary]


class Verdict(BaseModel):
    claim_id: str
    decision: str
    quoted_policy_clause: str
    reason: str


@app.get("/api/claims", response_model=ClaimList)
def claims() -> ClaimList:
    """The sample claims the auditor can be run against."""
    from minimal_crew import claims_store

    items: list[ClaimSummary] = []
    for claim in sorted(claims_store.load_claims().values(), key=lambda c: c["claim_id"]):
        line_items = claim.get("line_items", [])
        first = line_items[0]["item"] if line_items else "no line items"
        items.append(
            ClaimSummary(
                claim_id=claim["claim_id"],
                employee=claim.get("employee", "—"),
                submitted=claim.get("submitted", "—"),
                total=float(claim.get("total", 0)),
                currency=claim.get("currency", "USD"),
                line_item_count=len(line_items),
                narrative=f"{first} · {claim.get('notes', '')}".strip(" ·"),
            )
        )
    return ClaimList(claims=items)


def _audit_stream(claim_id: str) -> Iterator[str]:
    yield "retry: 3000\n\n"
    for event in crew_runner.run_audit_stream(claim_id):
        yield _sse(event)


@app.get(
    "/api/audit",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "Server-Sent Events for one compliance audit. Named events: `log`, "
                "`chunk`, `ping`, `done` (with a `verdict` object), `error`."
            ),
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
def audit(claim_id: str = Query(description="Claim id, e.g. CLM-1001")) -> StreamingResponse:
    """Audit one claim, streaming the auditor's progress as Server-Sent Events."""
    return StreamingResponse(
        _audit_stream(claim_id.strip()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/api/audit/{claim_id}",
    response_class=StreamingResponse,
    responses={200: {"description": "Same SSE stream as GET /api/audit."}},
)
def audit_post(claim_id: str) -> StreamingResponse:
    """POST alias for the same audit stream (claim id in the path)."""
    return StreamingResponse(
        _audit_stream(claim_id.strip()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", include_in_schema=False)
def index() -> StreamingResponse:
    """The page — served by the backend directly (no separate frontend image)."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return StreamingResponse(iter([html]), media_type="text/html; charset=utf-8")
