"""Supervisor: routes each job to one specialist subgraph.

Pattern: a router with structured output. No loop is needed, so it stays cheap and predictable.
Explicit job types and obvious inputs are routed by rules; only free-text requests reach the LLM.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from cre.agents_spec import load_agent, load_prompt
from cre.graphs.data_quality import build_dq_graph
from cre.graphs.lease import build_lease_graph
from cre.graphs.ownership import build_ownership_graph
from cre.graphs.state import JobState, ctx_of
from cre.llm import parse_structured
from cre.models import JobType


class Route(BaseModel):
    workflow: Literal["lease_extraction", "ownership_research", "data_quality"]
    address: str | None = None
    bbl: str | None = None


def classify(inp: dict[str, Any]) -> str | None:
    if inp.get("type") in {t.value for t in JobType}:
        return inp["type"]
    if inp.get("doc_id") or inp.get("path"):
        return JobType.LEASE_EXTRACTION
    if inp.get("address") or inp.get("bbl"):
        return JobType.OWNERSHIP_RESEARCH
    if inp.get("batch") or inp.get("source"):
        return JobType.DATA_QUALITY
    text = (inp.get("request") or "").lower()
    if re.search(r"\b(who owns|owner|ownership|llc behind)\b", text):
        return JobType.OWNERSHIP_RESEARCH
    if re.search(r"\b(duplicate|quality|clean|sweep|errors?)\b", text):
        return JobType.DATA_QUALITY
    return None


def route_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    inp = dict(state["input"])
    with ctx.tracer.span("supervisor.route", kind="agent", input=inp) as span:
        workflow = classify(inp)
        if workflow is None and ctx.provider != "heuristic" and inp.get("request"):
            spec = load_agent("supervisor")
            _, system = load_prompt(spec.prompt, spec.prompt_label)
            r = parse_structured(
                model=spec.model,
                system=system,
                user=inp["request"],
                output=Route,
                usage=ctx.usage,
                max_tokens=1024,
            )
            workflow = r.workflow
            inp.update({k: v for k, v in {"address": r.address, "bbl": r.bbl}.items() if v})
        if workflow is None:
            raise ValueError("could not route job: give type, doc_id/path, address/bbl or batch")
        span["output"] = workflow
    return {"job_type": str(workflow), "input": inp}


def build_supervisor_graph() -> StateGraph:
    g = StateGraph(JobState)
    g.add_node("route", route_node)
    g.add_node(JobType.LEASE_EXTRACTION.value, build_lease_graph().compile())
    g.add_node(JobType.OWNERSHIP_RESEARCH.value, build_ownership_graph().compile())
    g.add_node(JobType.DATA_QUALITY.value, build_dq_graph().compile())
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: s["job_type"], {t.value: t.value for t in JobType})
    for t in JobType:
        g.add_edge(t.value, END)
    return g
