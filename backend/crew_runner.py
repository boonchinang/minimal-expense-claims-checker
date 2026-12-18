"""Run the Expense Claims Checker and relay its progress as structured events.

CrewAI emits lifecycle events on a global bus. We register handlers once at import
and forward each event to whichever run is currently active. Because the bus has no
run identifier on its payloads, runs are strictly serialised: a second request while
one is in flight is rejected rather than having its events mixed into the first.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionErrorEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent,
    CrewKickoffFailedEvent,
    CrewKickoffStartedEvent,
)
from crewai.events.types.llm_events import LLMCallCompletedEvent, LLMStreamChunkEvent
from crewai.events.types.task_events import (
    TaskCompletedEvent,
    TaskFailedEvent,
    TaskStartedEvent,
)


def _jsonable(value: Any) -> Any:
    """Coerce a value into something json.dumps accepts.

    CrewAI puts pydantic models (e.g. UsageMetrics) on its events, which the stdlib
    encoder rejects. Models are dumped to their fields; anything else unknown falls
    back to str() so a stray object can never break the stream mid-run.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _jsonable(dump())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {k: _jsonable(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


@dataclass
class Event:
    kind: str  # log | chunk | done | error
    message: str = ""
    level: str = "info"  # info | step | success | error
    agent: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "message": self.message,
            "level": self.level,
            "agent": self.agent,
            "data": _jsonable(self.data),
        }


class _Sink:
    """The event queue for the one active run."""

    def __init__(self) -> None:
        self.q: queue.Queue[Event] = queue.Queue()
        self.cancelled = False

    def put(self, event: Event) -> None:
        if not self.cancelled:
            self.q.put(event)


_active: _Sink | None = None
_active_lock = threading.Lock()
_run_lock = threading.Lock()


def _sink() -> _Sink | None:
    return _active


def _role_of(event: Any) -> str | None:
    """Agent role from an event.

    The bus leaves ``agent_role`` unpopulated on most events, but carries the live
    objects; the task's agent is the reliable source.
    """
    for candidate in (
        getattr(getattr(event, "task", None), "agent", None),
        getattr(event, "agent", None),
    ):
        role = getattr(candidate, "role", None)
        if role:
            return str(role)
    return None


def _short(text: Any, limit: int = 300) -> str:
    s = str(text or "").strip()
    return s if len(s) <= limit else s[: limit - 1] + "…"


# ---- handlers (registered once, at import) ---------------------------------


@crewai_event_bus.on(CrewKickoffStartedEvent)
def _on_crew_start(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    agents = getattr(getattr(event, "crew", None), "agents", None) or []
    count = len(agents) or 1
    noun = "agent" if count == 1 else "agents"
    sink.put(Event("log", f"Crew started — sequential process, {count} {noun}", "step",
                    data={"crew": getattr(event, "crew_name", None)}))


@crewai_event_bus.on(AgentExecutionStartedEvent)
def _on_agent_start(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    role = _role_of(event)
    sink.put(Event("log", f"Agent started: {role or 'agent'}", "step", agent=role))


@crewai_event_bus.on(TaskStartedEvent)
def _on_task_start(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    role = _role_of(event)
    task = getattr(event, "task", None)
    sink.put(Event(
        "log",
        f"Task: {_short(getattr(task, 'description', ''))}",
        "info",
        agent=role,
        data={"phase": "task_start"},
    ))


@crewai_event_bus.on(TaskCompletedEvent)
def _on_task_done(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    role = _role_of(event)
    sink.put(Event(
        "log",
        f"Task completed — {_short(getattr(event, 'output', ''))}",
        "success",
        agent=role,
        data={"phase": "task_done"},
    ))


@crewai_event_bus.on(TaskFailedEvent)
def _on_task_failed(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    sink.put(Event("log", f"Task failed — {_short(getattr(event, 'error', ''))}",
                   "error", agent=_role_of(event)))


@crewai_event_bus.on(AgentExecutionCompletedEvent)
def _on_agent_done(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    role = _role_of(event)
    sink.put(Event("log", f"Agent finished: {role or 'agent'}", "success", agent=role))


@crewai_event_bus.on(AgentExecutionErrorEvent)
def _on_agent_error(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    sink.put(Event("log", f"Agent error — {_short(getattr(event, 'error', ''))}",
                   "error", agent=_role_of(event)))


@crewai_event_bus.on(LLMStreamChunkEvent)
def _on_chunk(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    text = getattr(event, "chunk", None)
    if text:
        sink.put(Event("chunk", str(text), "info", agent=_role_of(event)))


@crewai_event_bus.on(LLMCallCompletedEvent)
def _on_llm_done(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    usage = getattr(event, "usage", None) or {}
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    sink.put(Event(
        "log",
        f"Model call finished in {getattr(event, 'finish_reason', '?')}",
        "info",
        agent=_role_of(event),
        data={"model": getattr(event, "model", None), "total_tokens": total},
    ))


@crewai_event_bus.on(CrewKickoffCompletedEvent)
def _on_crew_done(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    sink.put(Event("log", "Crew completed", "success",
                   data={"total_tokens": getattr(event, "total_tokens", None)}))


@crewai_event_bus.on(CrewKickoffFailedEvent)
def _on_crew_failed(_source: Any, event: Any) -> None:
    if (sink := _sink()) is None:
        return
    sink.put(Event("error", f"Crew failed — {_short(getattr(event, 'error', ''))}", "error"))


# ---- the run ---------------------------------------------------------------


def run_audit_stream(claim_id: str) -> Iterator[Event]:
    """Run the Expense Claims Checker on one claim, yielding events as they happen.

    Shares the single-run lock and sink machinery: the CrewAI
    event bus carries no run identifier, so only one run may be active at a time.
    """
    global _active

    if not _run_lock.acquire(blocking=False):
        yield Event("error", "A run is already in progress. Wait for it to finish.", "error")
        return

    sink = _Sink()
    _active = sink
    started = time.monotonic()
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            from minimal_crew.expense_crew import build_expense_crew

            result = build_expense_crew(claim_id).kickoff()
            verdict = getattr(result, "pydantic", None)
            if verdict is None:
                outcome["error"] = "The auditor did not return a structured verdict."
            else:
                outcome["verdict"] = {
                    "claim_id": verdict.claim_id,
                    "decision": verdict.decision,
                    "quoted_policy_clause": verdict.quoted_policy_clause,
                    "reason": verdict.reason,
                }
                outcome["output"] = json.dumps(outcome["verdict"], indent=2, ensure_ascii=False)
            outcome["tokens"] = getattr(result, "token_usage", None)
        except TimeoutError:
            outcome["error"] = "TimeoutError: Audit timed out before completing."
        except Exception as exc:  # surfaced to the browser without leaking full prompts
            outcome["error"] = f"{type(exc).__name__}: {_short(exc, 300)}"
        finally:
            sink.q.put(Event("__end__"))

    worker = threading.Thread(target=work, name="audit-run", daemon=True)
    worker.start()

    finished = False
    last_ping = time.monotonic()
    ping_interval = 5.0
    try:
        while True:
            try:
                first = sink.q.get(timeout=0.2)
            except queue.Empty:
                if not worker.is_alive() and sink.q.empty():
                    finished = True
                    break
                now = time.monotonic()
                if now - last_ping >= ping_interval:
                    last_ping = now
                    yield Event("ping", "")
                continue

            batch = [first]
            while True:
                try:
                    batch.append(sink.q.get_nowait())
                except queue.Empty:
                    break

            done = any(e.kind == "__end__" for e in batch)
            batch = [e for e in batch if e.kind != "__end__"]
            chunks = "".join(e.message for e in batch if e.kind == "chunk")
            if chunks:
                yield Event("chunk", chunks)
            for e in batch:
                if e.kind != "chunk":
                    yield e
            if done:
                finished = True
                break
    finally:
        sink.cancelled = True
        if not finished:
            worker.join(timeout=300)
        _active = None
        _run_lock.release()

    if not finished:
        return

    elapsed = round(time.monotonic() - started, 2)
    if "error" in outcome:
        yield Event("error", outcome["error"], "error", data={"elapsed": elapsed})
    else:
        yield Event(
            "done",
            outcome.get("output", ""),
            "success",
            data={
                "elapsed": elapsed,
                "tokens": outcome.get("tokens"),
                "verdict": outcome.get("verdict"),
            },
        )



def is_busy() -> bool:
    return _run_lock.locked()