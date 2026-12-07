"""Shared graph state. Everything in it is JSON-serializable so the checkpointer can persist it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig

from cre.llm import Usage
from cre.tracing import Tracer


class JobState(TypedDict, total=False):
    # common
    job_id: str
    job_type: str
    input: dict[str, Any]
    status: str
    result: dict[str, Any]
    review_task_id: str | None
    decision: dict[str, Any] | None
    escalation_reasons: list[str]
    confidence: float
    steps: int
    tool_calls: int
    errors: list[str]
    proposal: dict[str, Any]
    # lease extraction
    doc_id: str
    pages: list[dict[str, Any]]
    extraction: dict[str, Any]
    verification: dict[str, Any]
    attempts: int
    feedback: str | None
    comp: dict[str, Any]
    # ownership research
    messages: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    chain: dict[str, Any]
    final: bool
    # data quality
    plan: list[str]
    findings: list[dict[str, Any]]
    proposals: list[str]


@dataclass
class RunContext:
    """Per-run objects that must not be checkpointed (tracer, cost meter)."""

    job_id: str
    provider: str
    tracer: Tracer
    usage: Usage = field(default_factory=Usage)
    retries: int = 0


def ctx_of(config: RunnableConfig) -> RunContext:
    return config["configurable"]["ctx"]
