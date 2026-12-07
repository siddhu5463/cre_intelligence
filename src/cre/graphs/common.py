"""Pieces every workflow shares: budgets, retried tool calls and the human review gate."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from cre.agents_spec import AgentSpec, load_agent
from cre.db import ReviewTask, session_scope, utcnow
from cre.graphs.state import JobState, RunContext, ctx_of
from cre.models import JobStatus, ReviewStatus, ToolError, ToolErrorCode
from cre.tools.writeback import apply_writeback, propose_writeback


def budget_exceeded(state: JobState, ctx: RunContext, spec: AgentSpec) -> str | None:
    b = spec.budgets
    if ctx.usage.cost_usd > b.max_cost_usd:
        return f"cost budget exceeded (${ctx.usage.cost_usd:.4f} > ${b.max_cost_usd})"
    if state.get("tool_calls", 0) > b.max_tool_calls:
        return f"tool call budget exceeded ({state.get('tool_calls')} > {b.max_tool_calls})"
    if ctx.usage.input_tokens + ctx.usage.output_tokens > b.max_tokens:
        return "token budget exceeded"
    return None


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, ToolError):
        return exc.code == ToolErrorCode.RATE_LIMITED
    return type(exc).__name__ in {
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
        "APITimeoutError",
    }


def with_retries(fn, ctx: RunContext):
    """Exponential backoff on rate limits and transient API errors; counts retries in the context."""

    def _before_sleep(_):
        ctx.retries += 1

    return retry(
        retry=retry_if_exception(_transient),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=0.5, max=8),
        before_sleep=_before_sleep,
        reraise=True,
    )(fn)


def call_tool(ctx: RunContext, tool_name: str, fn, /, **kwargs: Any) -> Any:
    with ctx.tracer.span(tool_name, kind="tool", input=kwargs) as span:
        out = with_retries(fn, ctx)(**kwargs)
        span["output"] = out
        return out


def review_gate(
    state: JobState,
    ctx: RunContext,
    spec: AgentSpec,
    *,
    record_type: str,
    record_id: str,
    change_set: dict[str, Any],
    evidence: list[dict[str, Any]],
    confidence: float,
    reasons: list[str],
    prompt_version: str | None,
) -> dict[str, Any]:
    """Propose the change; auto-approve when confident, otherwise pause for a human.

    On resume LangGraph re-runs this node from the top. propose_writeback is idempotent and
    apply_writeback writes at most once per key, so the re-run is safe.
    """
    threshold = spec.thresholds.get("auto_approve_confidence", 0.9)
    with ctx.tracer.span("propose_writeback", kind="tool", input={"record_id": record_id}) as span:
        task = propose_writeback(
            record_type=record_type,
            record_id=record_id,
            change_set=change_set,
            evidence=evidence,
            job_id=state["job_id"],
            reason="; ".join(reasons) or None,
            confidence=round(confidence, 3),
            agent_name=spec.name,
            agent_version=spec.version,
            prompt_version=prompt_version,
        )
        task_id = task.id
        span["output"] = {"review_task_id": task_id}

    if not reasons and confidence >= threshold:
        with session_scope() as s:
            t = s.get(ReviewTask, task_id)
            if t is not None and t.status == ReviewStatus.PENDING:
                t.status = ReviewStatus.APPROVED
                t.reviewer = f"auto:{spec.name}"
                t.decision_note = f"auto-approved: confidence {confidence:.2f} >= {threshold}"
                t.decided_at = utcnow()
        with ctx.tracer.span("apply_writeback", kind="tool", input={"review_task_id": task_id}) as span:
            span["output"] = apply_writeback(task_id)
        return {
            "status": JobStatus.SUCCEEDED.value,
            "review_task_id": task_id,
            "decision": {"decision": "approve", "reviewer": f"auto:{spec.name}"},
        }

    decision = interrupt({"review_task_id": task_id, "reasons": reasons, "confidence": confidence})
    # ---- resumed by POST /v1/reviews/{id}/decision ----
    if decision.get("decision") in {"approve", "edit"}:
        with ctx.tracer.span("apply_writeback", kind="tool", input={"review_task_id": task_id}) as span:
            span["output"] = apply_writeback(task_id)
        return {"status": JobStatus.SUCCEEDED.value, "review_task_id": task_id, "decision": decision}
    return {"status": JobStatus.REJECTED.value, "review_task_id": task_id, "decision": decision}


def review_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    """Graph node wrapping review_gate; reads the proposal the previous node put in state."""
    prop = state["proposal"]
    return review_gate(
        state,
        ctx_of(config),
        load_agent(prop["agent"]),
        record_type=prop["record_type"],
        record_id=prop["record_id"],
        change_set=prop["change_set"],
        evidence=prop["evidence"],
        confidence=state.get("confidence", 0.0),
        reasons=state.get("escalation_reasons", []),
        prompt_version=prop.get("prompt_version"),
    )
