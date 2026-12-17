# Expense Policy Checker

A [CrewAI](https://github.com/crewAIInc/crewAI) expense compliance auditor (`crewai==1.15.44`).
It checks one expense claim against the company claims policy and returns a
structured decision — nothing else. There is no topic crew in this repo: the
Minimal Crew (Research Analyst → Editor) section from `minimal-crew` was
removed, along with its `/api/run` endpoint and frontend section.

## What it does

One agent, **Expense Compliance Auditor** (temperature 0, `max_iter=5`, no
delegation), runs two sequential tasks: an analysis task that checks every line
item against a specific policy clause using the receipt evidence, then a verdict
task that returns a structured decision:

```json
{
  "claim_id": "CLM-1006",
  "decision": "ESCALATE",
  "quoted_policy_clause": "P-4.1 Minibar. Minibar charges are not reimbursable.",
  "reason": "The claim includes a $45 minibar charge that P-4.1 states is not reimbursable…"
}
```

`decision` is `APPROVE`, `ASK` (the employee must supply something the policy
requires), or `ESCALATE` (the policy forbids it, a threshold is unmet, or it
needs authority the auditor lacks).

**Tools — and only these two:** `read_claims_policy` and `view_receipt_metadata`,
both read-only. The auditor cannot modify a ledger, approve a payout, or contact
an employee; no tool exists that could, so the prohibition is structural rather
than a request to the model.

**Guardrails on the verdict task** (three, `guardrail_max_retries=2`): the quoted
clause must appear verbatim in `data/policy.md`; the verdict must not contradict
the settled facts computed in code (receipts on file, attendee list, claim age,
prohibited items); and any prohibited charge forces `ESCALATE`. A compliance
decision must be reproducible, so the auditor runs at temperature 0 — repeated
passes over all ten claims produce identical decisions and citations.

## Sample claims

Ten sample claims live in `data/`, each targeting a different clause. Each claim
carries exactly **one** defect, so the deciding clause is unambiguous. All ten
are in USD.

| Claim | Situation | Expected |
| --- | --- | --- |
| CLM-1001 | Client lunch, $48.50, itemized | APPROVE (P-1.1) |
| CLM-1002 | Dinner with wine: alcohol | ESCALATE (P-1.2) |
| CLM-1003 | Team meal, attendee list not attached | ASK (P-1.3) |
| CLM-1004 | Airport parking, $96, itemized | APPROVE (P-3.5) |
| CLM-1005 | Business class on an 11h flight | ESCALATE (P-3.2) |
| CLM-1006 | Hotel bill including minibar | ESCALATE (P-4.1) |
| CLM-1007 | Expense 109 days old | ESCALATE (P-5.2) |
| CLM-1008 | Dinner for a government official | ESCALATE (P-6.1) |
| CLM-1009 | Team meal, four attendees, list attached | APPROVE (P-1.3) |
| CLM-1010 | Airport parking, $45, itemized | APPROVE (P-3.5) |

The policy is `data/policy.md` — Expense Policy EXP-2026, v3.2, effective
2026-01-01. It is a compliance reference only; it does not grant approval
authority.

## Project structure

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── cicd/
│   └── cloudbuild.yaml        # Google Cloud Build + Cloud Run deploy
├── data/
│   ├── policy.md
│   └── claim_001.json … claim_010.json
├── src/
│   └── minimal_crew/
│       ├── __init__.py
│       ├── llm.py             # build_llm() from environment (no credentials in repo)
│       ├── expense_crew.py    # the auditor, tasks, guardrails, ClaimVerdict
│       ├── expense_tools.py   # the two read-only tools
│       ├── claims_store.py    # read-only claim and policy access
│       └── audit_cli.py       # CLI: audit one claim, or --all
└── backend/
    ├── .env.example
    ├── main.py                # FastAPI: /health, /api/config, /api/claims, /api/audit
    ├── crew_runner.py         # CrewAI event bus → SSE stream
    └── static/
        └── index.html         # the page (Expense Policy Checker only)
```

## Run it locally

```bash
python -m venv .venv
.venv/bin/python -m pip install -e . -r requirements.txt
cp backend/.env.example backend/.env   # fill in LLM_API_KEY (and LLM_MODEL)
cd backend && ../.venv/bin/uvicorn main:app --port 8000
```

Open <http://localhost:8000>. Pick a claim and press **Audit**; the audit trace
streams in as it happens and the compliance decision appears when it finishes.

CLI, without the web app:

```bash
.venv/bin/python -m minimal_crew.audit_cli CLM-1001
.venv/bin/python -m minimal_crew.audit_cli --all
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness probe (also reports whether an LLM key is configured) |
| `GET /api/config` | Model, process type; used to render the page |
| `GET /api/claims` | The sample claims, for the checker's claim list |
| `GET /api/audit?claim_id=…` | Audits one claim, streaming events; `done` carries the verdict |
| `POST /api/audit/{claim_id}` | Same audit stream, claim id in the path |
| `GET /` | The page itself |

The streaming endpoints are GETs so the browser can consume them with
`EventSource`. Runs are serialised: the CrewAI event bus carries no run id, so
a second concurrent request is rejected rather than having its output
interleaved with the first.

## Configuration

No credentials are stored in the repo — the model is read from the environment.

| Purpose | Preferred | Fallback |
| --- | --- | --- |
| Model | `LLM_MODEL` | `ANTHROPIC_MODEL`, then a built-in default |
| Base URL | `LLM_BASE_URL` | `ANTHROPIC_BASE_URL` |
| API key | `LLM_API_KEY` | `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` |
| Context window | `LLM_CONTEXT_WINDOW` | 131072 |

When a base URL is set, the endpoint is treated as OpenAI-compatible and the
model id is prefixed with `openai/` automatically, so vendor-namespaced ids such
as `alibaba/deepseek-v4.1-flash` route correctly. The deployed `minimal-crew`
site shows `gemini-3.5-flash-lite` as its model; to match it, set
`LLM_MODEL=gemini/gemini-3.5-flash-lite` (with a `GEMINI_API_KEY`).

## Deploy to Google Cloud Run

One-command deploy (Cloud Run builds the image for you):

```bash
gcloud run deploy minimal-expense-claims-checker --source . \
  --region asia-southeast1 --allow-unauthenticated --port 8000 \
  --set-env-vars LLM_MODEL=gemini/gemini-3.5-flash-lite \
  --update-secrets LLM_API_KEY=LLM_API_KEY:latest
```

Or use the Cloud Build pipeline in `cicd/cloudbuild.yaml`:

```bash
gcloud builds submit --config cicd/cloudbuild.yaml .
```

The API key must be supplied as a secret / environment variable in Cloud Run —
never commit it. Without a key, `/health` reports `llm_configured: false` and
audits fail with a clear "No LLM API key found" error.

## What was removed from minimal-crew

- `src/minimal_crew/crew.py` (the topic crew) and `src/minimal_crew/main.py`
  (its entry point). The shared `build_llm()` helper was moved verbatim into
  `src/minimal_crew/llm.py`, since the expense crew used it.
- The `/api/run` topic endpoint and the topic agents from `/api/config`.
- The entire Minimal Crew section of the frontend (Research Analyst / Editor
  cards, topic box, Run crew button, Live Output and Final Answer panels).

The expense crew, its guardrails, the two tools, `data/policy.md`, and the ten
sample claims are unchanged from `minimal-crew`.
