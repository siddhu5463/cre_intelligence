"""Run and resume jobs through the supervisor graph with a persistent checkpointer.

The checkpointer (SQLite locally, Postgres in docker compose) lets a crashed long-running job
resume from its last completed step, and lets a job paused for human review resume in a
different process once the reviewer decides.
"""

from __future__ import annotations

import sqlite3
import time
from functools import lru_cache
from typing import Any

from langgraph.types import Command

from cre.config import get_settings
from cre.db import Job, session_scope, utcnow
from cre.graphs.state import RunContext
from cre.graphs.supervisor import build_supervisor_graph
from cre.llm import provider as current_provider
from cre.models import JobStatus
from cre.tracing import Tracer, flush


@lru_cache(maxsize=1)
def get_checkpointer():
    settings = get_settings()
    if settings.is_postgres:  # pragma: no cover - exercised in docker compose
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg import Connection
        from psycopg.rows import dict_row

        conn = Connection.connect(
            settings.database_url.replace("postgresql+psycopg", "postgresql"),
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        )
        saver = PostgresSaver(conn)
        saver.setup()
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver

    if settings.checkpoint_path == ":memory:":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    return SqliteSaver(sqlite3.connect(settings.checkpoint_path, check_same_thread=False))


@lru_cache(maxsize=1)
def get_app():
    return build_supervisor_graph().compile(checkpointer=get_checkpointer())


def reset_runtime() -> None:
    get_app.cache_clear()
    get_checkpointer.cache_clear()


def _config(job_id: str, ctx: RunContext) -> dict[str, Any]:
    return {"configurable": {"thread_id": job_id, "ctx": ctx}, "recursion_limit": 60}


def _save(
    job_id: str, app, config: dict[str, Any], ctx: RunContext, started: float, error: str | None = None
) -> dict:
    snap = app.get_state(config, subgraphs=True)
    values = dict(snap.values)
    waiting = bool(snap.next)
    # values of a paused subgraph live in its own task state
    for task in snap.tasks:
        if task.state is not None and hasattr(task.state, "values"):
            values = {**values, **task.state.values}
    pending = [i.value for t in snap.tasks for i in (t.interrupts or ())]
    for task in snap.tasks:  # interrupts raised inside a subgraph
        sub = task.state
        if sub is not None and hasattr(sub, "tasks"):
            pending += [i.value for t in sub.tasks for i in (t.interrupts or ())]
    if pending and isinstance(pending[0], dict):
        values.setdefault("review_task_id", pending[0].get("review_task_id"))
        if not values.get("review_task_id"):
            values["review_task_id"] = pending[0].get("review_task_id")
    status = JobStatus.AWAITING_REVIEW if waiting else values.get("status") or JobStatus.SUCCEEDED
    if error:
        status = JobStatus.FAILED
    with session_scope() as s:
        job = s.get(Job, job_id)
        assert job is not None
        prev = job.result or {}
        trace = [*prev.get("trace", []), *ctx.tracer.spans]
        job.status = str(status)
        job.error = error
        job.cost_usd = round((job.cost_usd or 0) + ctx.usage.cost_usd, 6)
        job.latency_ms = round((job.latency_ms or 0) + (time.perf_counter() - started) * 1000, 1)
        job.trace_url = ctx.tracer.trace_url or job.trace_url
        job.result = {
            **(values.get("result") or {}),
            "job_type": values.get("job_type"),
            "review_task_id": values.get("review_task_id"),
            "escalation_reasons": values.get("escalation_reasons", []),
            "confidence": values.get("confidence"),
            "usage": {
                "input_tokens": ctx.usage.input_tokens,
                "output_tokens": ctx.usage.output_tokens,
                "llm_calls": ctx.usage.calls,
                "retries": ctx.retries,
            },
            "trace": trace,
        }
        job.locked_at = None
        return {"id": job.id, "status": job.status, "result": job.result, "cost_usd": job.cost_usd}


def run_job(job_id: str) -> dict:
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise KeyError(job_id)
        inp, jtype = dict(job.input), job.type
    ctx = RunContext(job_id=job_id, provider=current_provider(), tracer=Tracer(job_id))
    app = get_app()
    config = _config(job_id, ctx)
    started = time.perf_counter()
    state = app.get_state(config)
    payload: Any = None if state.next else {"job_id": job_id, "input": {"type": jtype, **inp}}
    try:
        with ctx.tracer.span(f"job.{jtype}", kind="agent", input=inp):
            app.invoke(payload, config)  # None resumes from the last checkpoint after a crash
    except Exception as exc:
        _save(job_id, app, config, ctx, started, error=f"{type(exc).__name__}: {exc}")
        flush()
        raise
    out = _save(job_id, app, config, ctx, started)
    flush()
    return out


def resume_job(job_id: str, decision: dict[str, Any]) -> dict:
    ctx = RunContext(job_id=job_id, provider=current_provider(), tracer=Tracer(job_id))
    app = get_app()
    config = _config(job_id, ctx)
    started = time.perf_counter()
    if not app.get_state(config).next:
        raise RuntimeError(f"job {job_id} is not waiting for review")
    with ctx.tracer.span("job.resume", kind="agent", input=decision):
        app.invoke(Command(resume=decision), config)
    out = _save(job_id, app, config, ctx, started)
    flush()
    return out


def create_job(
    job_type: str, inp: dict[str, Any], idempotency_key: str | None = None, submitted_by: str | None = None
) -> tuple[str, bool]:
    """Returns (job_id, created). Same idempotency key -> same job."""
    with session_scope() as s:
        if idempotency_key:
            existing = s.query(Job).filter_by(idempotency_key=idempotency_key).one_or_none()
            if existing is not None:
                return existing.id, False
        job = Job(
            type=job_type,
            input=inp,
            status=JobStatus.QUEUED,
            idempotency_key=idempotency_key,
            submitted_by=submitted_by,
            created_at=utcnow(),
        )
        s.add(job)
        s.flush()
        return job.id, True
