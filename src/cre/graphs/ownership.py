"""Ownership researcher: ReAct loop (think -> call one tool -> observe) with step and cost caps.

Pattern: ReAct, because the number of hops (deed -> LLC -> managing member -> parent) is not
known in advance. Every hop must cite a source that actually appeared in a tool result;
the finalize step checks that in code.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from cre.agents_spec import load_agent, load_prompt
from cre.graphs.common import budget_exceeded, call_tool, review_node
from cre.graphs.state import JobState, RunContext, ctx_of
from cre.llm import tool_turn
from cre.models import OwnershipChain, ToolError
from cre.tools.address import match_address
from cre.tools.ownership import lookup_deeds, lookup_entity, normalize_entity, search_sec_filings
from cre.tools.properties import lookup_property

AGENT = "ownership_researcher"


def _dump(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_dump(o) for o in obj]
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


TOOLS = {
    "lookup_property": (
        lambda address_or_bbl: _dump(lookup_property(address_or_bbl)),
        "Look up a Manhattan tax lot (PLUTO) by address or 10-digit BBL.",
        {"address_or_bbl": {"type": "string"}},
    ),
    "match_address": (
        lambda address: _dump(match_address(address)),
        "Normalize an address and match it to a BBL; returns candidates when unsure.",
        {"address": {"type": "string"}},
    ),
    "lookup_deeds": (
        lambda bbl: _dump(lookup_deeds(bbl)),
        "Recent ACRIS deeds for a BBL, newest first, with grantee and document id.",
        {"bbl": {"type": "string"}},
    ),
    "lookup_entity": (
        lambda name: _dump(lookup_entity(name)),
        "NY Department of State record for an LLC or corporation, incl. related entities.",
        {"name": {"type": "string"}},
    ),
    "search_sec_filings": (
        lambda query: _dump(search_sec_filings(query)),
        "Search SEC EDGAR filings that mention an entity; returns snippets and URLs.",
        {"query": {"type": "string"}},
    ),
}
SUBMIT_TOOL = {
    "name": "submit_ownership_chain",
    "description": "Submit the final ownership chain. Call exactly once when done or stuck.",
    "input_schema": OwnershipChain.model_json_schema(),
}


def tool_schemas() -> list[dict[str, Any]]:
    out = [
        {
            "name": n,
            "description": d,
            "input_schema": {
                "type": "object",
                "properties": p,
                "required": list(p),
                "additionalProperties": False,
            },
        }
        for n, (_, d, p) in TOOLS.items()
    ]
    return [*out, SUBMIT_TOOL]


def run_tool(ctx: RunContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name not in TOOLS:
        return {"error": "INVALID_INPUT", "message": f"unknown tool {name}"}
    fn = TOOLS[name][0]
    try:
        return {"result": call_tool(ctx, name, fn, **args)}
    except ToolError as exc:
        return exc.to_dict()
    except TypeError as exc:
        return {"error": "INVALID_INPUT", "message": str(exc)}


# --------------------------------------------------------------------------- policies
class HeuristicOwnershipPolicy:
    """Deterministic offline stand-in for the LLM: same tools, same loop, same caps."""

    def decide(self, state: JobState, ctx: RunContext) -> dict[str, Any]:
        obs = state.get("observations", [])
        inp = state["input"]
        last = obs[-1] if obs else None
        by_tool = [o for o in obs if "result" in o["output"]]
        if not obs:
            key = inp.get("bbl") or inp.get("address")
            return {"tool": "lookup_property", "args": {"address_or_bbl": key}}
        if last and "error" in last["output"]:
            return {
                "final": {
                    "notes": f"stopped: {last['tool']} returned {last['output']['error']}",
                    "address": inp.get("address"),
                    "bbl": inp.get("bbl"),
                }
            }
        prop = next(o["output"]["result"] for o in by_tool if o["tool"] == "lookup_property")
        deeds_obs = [o for o in by_tool if o["tool"] == "lookup_deeds"]
        if not deeds_obs:
            return {"tool": "lookup_deeds", "args": {"bbl": prop["bbl"]}}
        deeds = deeds_obs[0]["output"]["result"]
        latest = deeds[0]
        same_day = {d["grantee"] for d in deeds if d["doc_date"] == latest["doc_date"]}
        hops = [
            {
                "entity": latest["grantee"],
                "relation": "deed grantee",
                "source": latest["source"],
                "quote": f"{latest['doc_type']} {latest['doc_date']}: {latest['grantor']} to {latest['grantee']}",
            }
        ]
        if len(same_day) > 1:
            return {
                "final": {
                    "bbl": prop["bbl"],
                    "address": prop["address"],
                    "hops": hops,
                    "conflict": True,
                    "notes": f"conflicting same-day deeds to {sorted(same_day)}",
                }
            }
        current = latest["grantee"]
        for o in by_tool:
            if o["tool"] == "lookup_entity":
                ent = o["output"]["result"]
                mm = next((r["name"] for r in ent["related"] if r["relation"] == "managing member"), None)
                if mm:
                    hops.append(
                        {
                            "entity": mm,
                            "relation": "managing member",
                            "source": ent["source"],
                            "quote": f"{ent['name']}: managing member {mm}",
                        }
                    )
                    current = mm
        looked_up = {normalize_entity(o["args"]["name"]) for o in obs if o["tool"] == "lookup_entity"}
        if normalize_entity(current) not in looked_up:
            return {"tool": "lookup_entity", "args": {"name": current}}
        sec = [o for o in by_tool if o["tool"] == "search_sec_filings"]
        if not sec:
            return {"tool": "search_sec_filings", "args": {"query": current}}
        hits = sec[0]["output"]["result"]
        if hits:
            hit = hits[0]
            hops.append(
                {
                    "entity": hit["company"],
                    "relation": "parent company",
                    "source": hit["source"],
                    "quote": hit["snippet"],
                }
            )
            return {
                "final": {
                    "bbl": prop["bbl"],
                    "address": prop["address"],
                    "hops": hops,
                    "parent_company": hit["company"],
                }
            }
        return {
            "final": {
                "bbl": prop["bbl"],
                "address": prop["address"],
                "hops": hops,
                "notes": "no SEC filing names a parent",
            }
        }


class ClaudeOwnershipPolicy:
    def __init__(self):
        self.spec = load_agent(AGENT)
        self.prompt_version, self.system = load_prompt(self.spec.prompt, self.spec.prompt_label)

    def decide(self, state: JobState, ctx: RunContext) -> dict[str, Any]:
        msgs = list(state.get("messages") or [])
        if not msgs:
            msgs = [{"role": "user", "content": f"Research the ownership of: {json.dumps(state['input'])}"}]
        with ctx.tracer.span("llm_turn", kind="generation", model=self.spec.model) as span:
            before = ctx.usage.cost_usd
            resp = tool_turn(
                model=self.spec.model,
                system=self.system,
                messages=msgs,
                tools=tool_schemas(),
                usage=ctx.usage,
                effort=self.spec.effort,
            )
            span["cost_usd"] = round(ctx.usage.cost_usd - before, 6)
        content = [b.model_dump(exclude_none=True) for b in resp.content]
        msgs.append({"role": "assistant", "content": content})
        calls = [b for b in content if b.get("type") == "tool_use"]
        if not calls:
            return {"final": {"notes": "model stopped without submitting a chain"}, "messages": msgs}
        call = calls[0]  # one tool per step keeps the step cap meaningful
        if call["name"] == "submit_ownership_chain":
            return {"final": call["input"], "messages": msgs, "tool_use_id": call["id"]}
        return {
            "tool": call["name"],
            "args": call["input"],
            "messages": msgs,
            "tool_use_id": call["id"],
            "extra_calls": [c["id"] for c in calls[1:]],
        }


def get_policy(provider: str):
    return HeuristicOwnershipPolicy() if provider == "heuristic" else ClaudeOwnershipPolicy()


# --------------------------------------------------------------------------- nodes
def agent_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    spec = load_agent(AGENT)
    steps = state.get("steps", 0)
    if steps >= spec.budgets.max_steps or (why := budget_exceeded(state, ctx, spec)):
        reason = f"step cap reached ({spec.budgets.max_steps})" if steps >= spec.budgets.max_steps else why
        return {
            "final": True,
            "chain": {"notes": reason, **(state.get("chain") or {})},
            "escalation_reasons": [*state.get("escalation_reasons", []), reason],
        }
    action = get_policy(ctx.provider).decide(state, ctx)
    update: dict[str, Any] = {"steps": steps + 1}
    if "messages" in action:
        update["messages"] = action["messages"]
    if "final" in action:
        update["final"] = True
        update["chain"] = action["final"]
        return update
    output = run_tool(ctx, action["tool"], action["args"])
    obs = [*state.get("observations", []), {"tool": action["tool"], "args": action["args"], "output": output}]
    update.update(observations=obs, tool_calls=state.get("tool_calls", 0) + 1)
    if "tool_use_id" in action:  # feed the result back to Claude
        results = [
            {
                "type": "tool_result",
                "tool_use_id": action["tool_use_id"],
                "content": json.dumps(output, default=str)[:6000],
                "is_error": "error" in output,
            }
        ]
        results += [
            {
                "type": "tool_result",
                "tool_use_id": i,
                "is_error": True,
                "content": "Skipped: call one tool per step.",
            }
            for i in action.get("extra_calls", [])
        ]
        update["messages"] = [*update["messages"], {"role": "user", "content": results}]
    return update


def after_agent(state: JobState) -> str:
    return "finalize" if state.get("final") else "agent"


def finalize_node(state: JobState, config: RunnableConfig) -> dict[str, Any]:
    ctx = ctx_of(config)
    load_agent(AGENT)
    chain = OwnershipChain.model_validate(
        {k: v for k, v in (state.get("chain") or {}).items() if k in OwnershipChain.model_fields}
    )
    reasons = list(state.get("escalation_reasons", []))
    seen = json.dumps([o["output"] for o in state.get("observations", [])], default=str)
    with ctx.tracer.span("verify_chain", kind="evaluator") as span:
        unsupported = [h.entity for h in chain.hops if not h.source or h.source not in seen]
        span["output"] = {"unsupported_hops": unsupported}
    if unsupported:
        reasons.append(f"hops without a source seen in tool results: {unsupported}")
    if chain.conflict:
        reasons.append(f"conflicting evidence: {chain.notes}")
    if not chain.parent_company:
        reasons.append(f"no parent company found: {chain.notes}")
    if not chain.bbl:
        reasons.append("no BBL")
    confidence = 1.0 if not reasons else 0.4
    pv = getattr(get_policy(ctx.provider), "prompt_version", "rules-v1")
    result = {
        "chain": chain.model_dump(),
        "confidence": confidence,
        "escalation_reasons": reasons,
        "steps": state.get("steps", 0),
        "tool_calls": state.get("tool_calls", 0),
    }
    return {
        "proposal": {
            "agent": AGENT,
            "record_type": "ownership",
            "record_id": chain.bbl or f"unknown:{state['job_id']}",
            "change_set": {"chain": chain.model_dump(), "parent_company": chain.parent_company},
            "evidence": [h.model_dump() for h in chain.hops],
            "prompt_version": pv,
        },
        "result": result,
        "confidence": confidence,
        "escalation_reasons": reasons,
    }


def build_ownership_graph() -> StateGraph:
    g = StateGraph(JobState)
    g.add_node("agent", agent_node)
    g.add_node("finalize", finalize_node)
    g.add_node("review", review_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"agent": "agent", "finalize": "finalize"})
    g.add_edge("finalize", "review")
    g.add_edge("review", END)
    return g
