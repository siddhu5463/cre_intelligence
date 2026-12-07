"""Data quality sweep: plan -> execute -> review_suspicious -> propose.

Pattern: plan-and-execute. Batch work: plan the checks once, run cheap rule checks in code
over every row (in parallel), send only the rows rules cannot settle to the LLM, then
propose all fixes to the review queue in bulk. Nothing is written without approval.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from cre.agents_spec import load_agent, load_prompt
from cre.db import LeaseCompRow, Property, row_to_dict, session_scope
from cre.graphs.state import JobState, ctx_of
from cre.llm import parse_structured
from cre.models import JobStatus
from cre.tools.address import normalize_address
from cre.tools.writeback import propose_writeback

AGENT = "data_quality"
CHECK_CATALOG = {
    "duplicates": "same building, tenant and commencement date stored twice",
    "rent_range": "base rent per RSF outside the plausible range",
    "sf_vs_building": "leased area larger than the whole building",
    "date_order": "expiration date before commencement date",
    "address_bbl": "stored address does not belong to the stored BBL",
}


class CheckPlan(BaseModel):
    checks: list[str]
    rationale: str


def _load_batch(inp: dict[str, Any]) -> tuple[list[dict], dict[str, dict]]:
    with session_scope() as s:
        q = s.query(LeaseCompRow)
        if inp.get("source"):
            q = q.filter(LeaseCompRow.source == inp["source"])
        if inp.get("limit"):
            q = q.limit(int(inp["limit"]))
        rows = [row_to_dict(r) for r in q.all()]
        props = {p.bbl: row_to_dict(p) for p in s.query(Property).all()}
    return rows, props


def plan_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    rows, _ = _load_batch(state["input"])
    profile = {
        "rows": len(rows),
        "with_bbl": sum(bool(r["bbl"]) for r in rows),
        "with_dates": sum(bool(r["commencement_date"]) for r in rows),
    }
    with ctx.tracer.span("plan", kind="agent", input=profile) as span:
        if ctx.provider == "heuristic":
            plan = list(CHECK_CATALOG)
        else:
            _, system = load_prompt(spec.prompt, spec.prompt_label)
            p = parse_structured(
                model=spec.model,
                system=system,
                output=CheckPlan,
                usage=ctx.usage,
                user=f"Batch profile: {profile}\nAvailable checks: {CHECK_CATALOG}\n"
                "Choose the checks worth running on this batch.",
            )
            plan = [c for c in p.checks if c in CHECK_CATALOG] or list(CHECK_CATALOG)
        span["output"] = plan
    return {"plan": plan, "steps": 1}


def _check_rent(r: dict, props: dict, t: dict) -> list[dict]:
    psf = r["base_rent_psf"]
    if psf is None or t["rent_psf_min"] <= psf <= t["rent_psf_max"]:
        return []
    fix = round(psf / 10, 2) if t["rent_psf_min"] <= psf / 10 <= t["rent_psf_max"] else None
    return [
        {
            "comp_id": r["id"],
            "error": "rent_10x" if fix else "rent_range",
            "detail": f"base rent ${psf}/RSF outside [{t['rent_psf_min']}, {t['rent_psf_max']}]",
            "fix": {"base_rent_psf": fix} if fix else None,
        }
    ]


def _check_sf(r: dict, props: dict, t: dict) -> list[dict]:
    p = props.get(r["bbl"] or "")
    if not p or not r["rentable_sf"] or not p["bldg_area"] or r["rentable_sf"] <= p["bldg_area"]:
        return []
    return [
        {
            "comp_id": r["id"],
            "error": "sf_exceeds_building",
            "detail": f"{r['rentable_sf']:,} RSF > building area {p['bldg_area']:,}",
            "fix": None,
        }
    ]


def _check_dates(r: dict, props: dict, t: dict) -> list[dict]:
    c, e = r["commencement_date"], r["expiration_date"]
    if not c or not e or date.fromisoformat(c) < date.fromisoformat(e):
        return []
    return [
        {
            "comp_id": r["id"],
            "error": "swapped_dates",
            "detail": f"commencement {c} >= expiration {e}",
            "fix": {"commencement_date": e, "expiration_date": c},
        }
    ]


def _check_bbl(r: dict, props: dict, t: dict) -> list[dict]:
    p = props.get(r["bbl"] or "")
    if not p or not r["address"]:
        return []
    if normalize_address(r["address"]) == p["norm_address"]:
        return []
    norm = normalize_address(r["address"])
    right = next((b for b, q in props.items() if q["norm_address"] == norm), None)
    return [
        {
            "comp_id": r["id"],
            "error": "bbl_mismatch",
            "detail": f"address '{r['address']}' is not BBL {r['bbl']} ({p['address']})",
            "fix": {"bbl": right} if right else None,
        }
    ]


def _check_duplicates(rows: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    out = []
    for r in sorted(rows, key=lambda r: (r["created_at"] or "", r["id"])):
        key = (
            normalize_address(r["address"] or ""),
            (r["tenant"] or "").lower().strip(),
            r["commencement_date"],
            r["rentable_sf"],
        )
        if key in seen:
            first = seen[key]
            out.append(
                {
                    "comp_id": r["id"],
                    "error": "duplicate",
                    "detail": f"duplicate of {first['id']}",
                    "fix": {"_action": "delete_duplicate", "duplicate_of": first["id"]},
                }
            )
        else:
            seen[key] = r
    return out


ROW_CHECKS = {
    "rent_range": _check_rent,
    "sf_vs_building": _check_sf,
    "date_order": _check_dates,
    "address_bbl": _check_bbl,
}


def execute_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    rows, props = _load_batch(state["input"])
    t = spec.thresholds
    findings: list[dict] = []
    with ctx.tracer.span(
        "execute_checks", kind="chain", input={"rows": len(rows), "plan": state["plan"]}
    ) as span:
        with ThreadPoolExecutor(max_workers=4) as pool:

            def run_check(check: str) -> list[dict]:
                return [f for r in rows for f in ROW_CHECKS[check](r, props, t)]

            futures = [pool.submit(run_check, c) for c in state["plan"] if c in ROW_CHECKS]
            for fut in futures:
                findings.extend(fut.result())
        if "duplicates" in state["plan"]:
            findings.extend(_check_duplicates(rows))
        span["output"] = {"findings": len(findings)}
    return {
        "findings": findings,
        "steps": state.get("steps", 0) + 1,
        "tool_calls": len(rows) * len(state["plan"]),
    }


class RowFix(BaseModel):
    comp_id: str
    is_error: bool
    fix: dict[str, Any] | None
    reason: str


class RowFixes(BaseModel):
    rows: list[RowFix]


def review_suspicious_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    """Rows the rules flagged but could not fix go to the LLM (capped); offline they stay fix-less."""
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    unresolved = [f for f in state["findings"] if f["fix"] is None]
    if ctx.provider == "heuristic" or not unresolved:
        return {}
    cap = int(spec.thresholds.get("llm_review_max_rows", 50))
    _, system = load_prompt(spec.prompt, spec.prompt_label)
    with ctx.tracer.span("llm_review", kind="generation", input={"rows": min(cap, len(unresolved))}):
        out = parse_structured(
            model=spec.model,
            system=system,
            output=RowFixes,
            usage=ctx.usage,
            user=f"Flagged rows: {unresolved[:cap]}",
        )
    fixes = {r.comp_id: r for r in out.rows}
    findings = []
    for f in state["findings"]:
        r = fixes.get(f["comp_id"])
        if r is not None and f["fix"] is None:
            f = {**f, "fix": r.fix, "detail": f["detail"] + f" | LLM: {r.reason}"}
        findings.append(f)
    return {"findings": findings}


def propose_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    ids = []
    with ctx.tracer.span("propose_bulk", kind="tool", input={"findings": len(state["findings"])}) as span:
        with session_scope() as s:
            for f in state["findings"]:
                change = f["fix"] or {"_flag": f["error"]}
                task = propose_writeback(
                    record_type="lease_comp_fix",
                    record_id=f["comp_id"],
                    change_set=change,
                    evidence=[{"check": f["error"], "detail": f["detail"]}],
                    job_id=state["job_id"],
                    reason=f["detail"],
                    confidence=0.9 if f["fix"] else 0.3,
                    agent_name=spec.name,
                    agent_version=spec.version,
                    prompt_version="rules-v1",
                    session=s,
                )
                ids.append(task.id)
        span["output"] = {"review_tasks": len(ids)}
    status = (JobStatus.AWAITING_REVIEW if ids else JobStatus.SUCCEEDED).value
    by_type: dict[str, int] = {}
    for f in state["findings"]:
        by_type[f["error"]] = by_type.get(f["error"], 0) + 1
    return {
        "proposals": ids,
        "status": status,
        "result": {
            "findings": state["findings"],
            "review_task_ids": ids,
            "by_type": by_type,
            "plan": state["plan"],
        },
    }


def build_dq_graph() -> StateGraph:
    g = StateGraph(JobState)
    g.add_node("plan", plan_node)
    g.add_node("execute", execute_node)
    g.add_node("review_suspicious", review_suspicious_node)
    g.add_node("propose", propose_node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", "review_suspicious")
    g.add_edge("review_suspicious", "propose")
    g.add_edge("propose", END)
    return g
