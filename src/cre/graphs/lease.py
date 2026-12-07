"""Lease extractor: parse -> extract -> verify (reflection) -> normalize -> route.

Pattern: extract, then reflect. The fields are known up front; the risk is wrong values,
so a verification step that checks every quote against its page pays for itself.
"""

from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from cre.agents_spec import load_agent
from cre.citations import quote_on_page, value_in_quote
from cre.db import Property, session_scope
from cre.extractors.lease import get_extractor
from cre.graphs.common import budget_exceeded, call_tool, review_node
from cre.graphs.state import JobState, ctx_of
from cre.models import LEASE_FIELDS, LeaseExtraction, ToolError
from cre.normalize import (
    base_rent_psf,
    floor,
    lease_type,
    months,
    net_effective_rent,
    parse_date,
    square_feet,
    ti_psf,
)
from cre.parsing import Page
from cre.tools.address import match_address
from cre.tools.documents import ingest_document, parsed_from_db

AGENT = "lease_extractor"
REQUIRED = ["tenant_name", "premises_address", "rentable_square_feet", "base_rent", "lease_term"]


def parse_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    inp = state["input"]
    if inp.get("doc_id"):
        doc = call_tool(ctx, "parse_document", parsed_from_db, doc_id=inp["doc_id"])
    else:
        doc = call_tool(ctx, "parse_document", ingest_document, path=inp["path"])
    return {
        "doc_id": doc.doc_id,
        "pages": [p.model_dump() for p in doc.pages],
        "attempts": 0,
        "tool_calls": state.get("tool_calls", 0) + 1,
        "escalation_reasons": [],
        "errors": [],
    }


def extract_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    extractor = get_extractor(spec, ctx.provider)
    pages = [Page(**p) for p in state["pages"]]
    with ctx.tracer.span(
        "extract",
        kind="generation",
        input={"attempt": state.get("attempts", 0) + 1},
        model=spec.model if ctx.provider != "heuristic" else "regex",
    ) as span:
        cost_before = ctx.usage.cost_usd
        new = extractor.extract(pages, ctx.usage, feedback=state.get("feedback"))
        span["cost_usd"] = round(ctx.usage.cost_usd - cost_before, 6)
        span["output"] = {k: v.value for k, v in new.fields().items()}
    merged = new.model_dump()
    prev = state.get("extraction")
    if prev and state.get("verification"):  # keep fields that already passed the check
        for f, ok in state["verification"]["fields"].items():
            if ok == "verified":
                merged[f] = prev[f]
    return {
        "extraction": merged,
        "attempts": state.get("attempts", 0) + 1,
        "steps": state.get("steps", 0) + 1,
    }


def verify_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    """Code checks, not the LLM: each quote must be on its page and contain its value."""
    ctx = ctx_of(config)
    pages = {p["page"]: p["text"] for p in state["pages"]}
    ext = LeaseExtraction.model_validate(state["extraction"])
    status: dict[str, str] = {}
    problems: list[str] = []
    with ctx.tracer.span("verify_citations", kind="evaluator") as span:
        for name, fe in ext.fields().items():
            if fe.value is None:
                status[name] = "missing"
                if name in REQUIRED:
                    problems.append(f"{name}: required field not found")
                continue
            page_text = pages.get(fe.page or -1)
            if page_text is None:
                status[name] = "bad_page"
                problems.append(f"{name}: cited page {fe.page} does not exist")
            elif not quote_on_page(fe.quote, page_text):
                status[name] = "quote_not_found"
                problems.append(f"{name}: quote {fe.quote!r} is not on page {fe.page}")
            elif not value_in_quote(fe.value, fe.quote):
                status[name] = "value_not_in_quote"
                problems.append(f"{name}: value {fe.value!r} does not appear in its quote")
            else:
                status[name] = "verified"
        span["output"] = status
    verified = sum(s == "verified" for s in status.values())
    present = sum(s != "missing" for s in status.values())
    ctx.tracer.score("citation_valid", verified / present if present else 0.0)
    return {
        "verification": {"fields": status, "problems": problems},
        "feedback": "\n".join(problems) if problems else None,
    }


def after_verify(state: JobState) -> str:
    spec = load_agent(AGENT)
    max_retries = int(spec.thresholds.get("max_reextract_attempts", 1))
    if state["verification"]["problems"] and state.get("attempts", 0) <= max_retries:
        return "extract"
    return "normalize"


def normalize_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    ext = LeaseExtraction.model_validate(state["extraction"])
    status = state["verification"]["fields"]
    reasons = list(state.get("escalation_reasons", []))
    f = ext.fields()

    rsf = square_feet(f["rentable_square_feet"].value)
    psf = base_rent_psf(f["base_rent"].value, rsf)
    term = months(f["lease_term"].value)
    free = months(f["free_rent"].value)
    ti = ti_psf(f["ti_allowance"].value, rsf)
    comm = parse_date(f["commencement_date"].value)
    comp: dict[str, Any] = {
        "tenant": (f["tenant_name"].value or "").strip() or None,
        "address": f["premises_address"].value,
        "floor": floor(f["floor"].value),
        "rentable_sf": rsf,
        "base_rent_psf": psf,
        "term_months": int(term) if term is not None else None,
        "free_rent_months": free,
        "ti_allowance_psf": ti,
        "lease_type": lease_type(f["lease_type"].value),
        "commencement_date": comm.isoformat() if comm else None,
        "bbl": None,
    }
    comp["net_effective_rent_psf"] = net_effective_rent(psf, comp["term_months"], free, ti)
    if comm and comp["term_months"]:
        y, m = divmod(comm.month - 1 + comp["term_months"], 12)
        comp["expiration_date"] = comm.replace(year=comm.year + y, month=m + 1).isoformat()

    address_conf = 0.0
    if comp["address"]:
        try:
            match = call_tool(ctx, "match_address", match_address, raw=comp["address"])
            address_conf = match.confidence
            if match.bbl:
                comp["bbl"] = match.bbl
            else:
                reasons.append(f"address not matched to a BBL (best score {match.confidence:.2f})")
        except ToolError as exc:
            reasons.append(f"address match failed: {exc.code}")
    else:
        reasons.append("no premises address")

    # Unit and sanity checks in code.
    if psf is not None and not 10 <= psf <= 500:
        reasons.append(f"base rent ${psf}/RSF outside plausible range; check monthly vs annual")
    if comp["bbl"] and rsf:
        with session_scope() as s:
            prop = s.get(Property, comp["bbl"])
            if prop and prop.bldg_area and rsf > prop.bldg_area:
                reasons.append(f"rentable SF {rsf:,} exceeds building area {prop.bldg_area:,}")
    for name, st in status.items():
        if st not in {"verified", "missing"}:
            reasons.append(f"citation check failed for {name} ({st})")
    for name in REQUIRED:
        if status.get(name) == "missing":
            reasons.append(f"required field missing: {name}")
    if (why := budget_exceeded(state, ctx, spec)) is not None:
        reasons.append(why)

    required_ok = sum(status.get(n) == "verified" for n in REQUIRED) / len(REQUIRED)
    confidence = round(required_ok * min(1.0, address_conf), 3)
    citations = {
        name: {
            "doc_id": state["doc_id"],
            "page": fe.page,
            "quote": fe.quote,
            "verified": status[name] == "verified",
        }
        for name, fe in f.items()
        if fe.value is not None
    }
    comp["citations"] = citations
    comp["doc_id"] = state["doc_id"]
    comp["job_id"] = state["job_id"]
    return {"comp": comp, "confidence": confidence, "escalation_reasons": reasons}


def propose_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    comp = state["comp"]
    record_id = "comp_" + hashlib.sha256(state["doc_id"].encode()).hexdigest()[:20]
    evidence = [{"field": k, **v} for k, v in comp["citations"].items()]
    pv = getattr(get_extractor(spec, ctx.provider), "prompt_version", None)
    return {
        "proposal": {
            "agent": AGENT,
            "record_type": "lease_comp",
            "record_id": record_id,
            "change_set": comp,
            "evidence": evidence,
            "prompt_version": pv,
        },
        "result": {
            "comp_id": record_id,
            "comp": comp,
            "confidence": state["confidence"],
            "escalation_reasons": state.get("escalation_reasons", []),
            "verification": state["verification"]["fields"],
            "prompt_version": pv,
        },
    }


def build_lease_graph() -> StateGraph:
    g = StateGraph(JobState)
    g.add_node("parse", parse_node)
    g.add_node("extract", extract_node)
    g.add_node("verify", verify_node)
    g.add_node("normalize", normalize_node)
    g.add_node("propose", propose_node)
    g.add_node("review", review_node)
    g.add_edge(START, "parse")
    g.add_edge("parse", "extract")
    g.add_edge("extract", "verify")
    g.add_conditional_edges("verify", after_verify, {"extract": "extract", "normalize": "normalize"})
    g.add_edge("normalize", "propose")
    g.add_edge("propose", "review")
    g.add_edge("review", END)
    return g


__all__ = ["build_lease_graph", "LEASE_FIELDS"]
