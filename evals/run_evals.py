"""Run evals against the gold sets and enforce the quality gates.

  python evals/run_evals.py --agent all
  python evals/run_evals.py --agent lease_extractor --provider anthropic --prompt-version v2 --limit 40

Each run uses a fresh temporary database. Writes evals/reports/<agent>-<provider>.json and a
markdown summary (also printed). Exit code 1 if any gate fails.
With LANGFUSE_* set, results are also logged to Langfuse as dataset runs with scores.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = tempfile.mkdtemp(prefix="cre-eval-")
os.environ["DATABASE_URL"] = f"sqlite:///{TMP}/eval.db"
os.environ["CRE_CHECKPOINT_PATH"] = ":memory:"
os.environ["CRE_UPLOAD_DIR"] = f"{TMP}/uploads"
os.environ.pop("CRE_BOOTSTRAP_ADMIN_KEY", None)
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from cre.db import Job, LeaseCompRow, session_scope  # noqa: E402
from cre.graphs.runner import create_job, run_job  # noqa: E402
from cre.seed import seed_all  # noqa: E402
from cre.tools.documents import ingest_document  # noqa: E402
from evals.scorers import (  # noqa: E402
    CITATION_FIELD,
    SCORED_FIELDS,
    check_gates,
    field_correct,
    is_fabrication,
    p95,
    precision_recall,
)

DATASETS = ROOT / "evals" / "datasets"
REPORTS = ROOT / "evals" / "reports"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _job(job_id: str) -> dict:
    with session_scope() as s:
        j = s.get(Job, job_id)
        return {
            "status": j.status,
            "result": j.result or {},
            "cost": j.cost_usd or 0.0,
            "latency": j.latency_ms or 0.0,
        }


# ----------------------------------------------------------------------------- lease
def eval_lease(limit: int | None, split: str) -> tuple[dict, list[dict]]:
    gold_rows = [
        g for g in load_jsonl(DATASETS / "lease_gold.jsonl") if split == "all" or g["split"] == split
    ]
    if not (ROOT / gold_rows[0]["file"]).exists():
        raise SystemExit("lease documents missing: run `python scripts/generate_leases.py` first")
    gold_rows = gold_rows[:limit] if limit else gold_rows
    cases, correct, total = [], 0, 0
    claims = fabricated = cited = verified = 0
    adv_total = adv_fab = 0
    addr_ok = escalated = auto_approved = silent_errors = 0
    costs, lats = [], []
    by_template: dict[str, list[int]] = {}
    for g in gold_rows:
        doc = ingest_document(ROOT / g["file"])
        jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
        t0 = time.perf_counter()
        try:
            run_job(jid)
        except Exception as exc:  # a crash counts as all-wrong, not as a skipped case
            print(f"  {g['id']}: job error {exc}", file=sys.stderr)
        lats.append(time.perf_counter() - t0)
        j = _job(jid)
        comp = j["result"].get("comp", {})
        ver = j["result"].get("verification", {})
        costs.append(j["cost"])
        escalated += j["status"] == "awaiting_review"
        fields = {}
        doc_ok = 0
        for f in SCORED_FIELDS:
            gv, pv = g["gold"].get(f), comp.get(f)
            ok = field_correct(f, gv, pv)
            vstatus = ver.get(CITATION_FIELD[f])
            v_ok = None if vstatus in (None, "missing") else vstatus == "verified"
            if pv is not None:
                claims += 1
                fabricated += is_fabrication(f, gv, pv, v_ok)
            if v_ok is not None:
                cited += 1
                verified += v_ok
            if gv is None and f in {"free_rent_months", "ti_allowance_psf"}:
                adv_total += 1
                adv_fab += pv is not None
            fields[f] = {"gold": gv, "pred": pv, "ok": ok}
            correct += ok
            doc_ok += ok
            total += 1
        addr_ok += comp.get("bbl") == g["gold"]["bbl"]
        if j["status"] == "succeeded":
            auto_approved += 1
            silent_errors += doc_ok < len(SCORED_FIELDS)
        by_template.setdefault(g["template"], [0, 0])
        by_template[g["template"]][0] += doc_ok
        by_template[g["template"]][1] += len(SCORED_FIELDS)
        cases.append(
            {
                "id": g["id"],
                "template": g["template"],
                "status": j["status"],
                "fields": fields,
                "escalation_reasons": j["result"].get("escalation_reasons", []),
            }
        )
    n = len(gold_rows)
    seen = [t for t in by_template if t not in {"loi", "scanned"}]
    held = [t for t in by_template if t in {"loi", "scanned"}]

    def acc(ts: list[str]) -> float:
        c = sum(by_template[t][0] for t in ts)
        tot = sum(by_template[t][1] for t in ts)
        return c / tot if tot else 0.0

    metrics = {
        "cases": n,
        "field_accuracy": correct / total,
        "field_accuracy_seen_formats": acc(seen),
        "field_accuracy_held_out_formats": acc(held),
        "citation_validity": verified / cited if cited else 0.0,
        "fabricated_evidence_rate": fabricated / claims if claims else 0.0,
        "adversarial_fabrication_rate": adv_fab / adv_total if adv_total else 0.0,
        "address_match_accuracy": addr_ok / n,
        "escalation_rate": escalated / n,
        "silent_error_rate": silent_errors / auto_approved if auto_approved else 0.0,
        "cost_per_job_usd": sum(costs) / n,
        "p95_latency_s": p95(lats),
        **{f"accuracy_{t}": by_template[t][0] / by_template[t][1] for t in sorted(by_template)},
    }
    return metrics, cases


# ----------------------------------------------------------------------------- ownership
def eval_ownership(limit: int | None) -> tuple[dict, list[dict]]:
    gold_rows = load_jsonl(DATASETS / "ownership_gold.jsonl")
    gold_rows = gold_rows[:limit] if limit else gold_rows
    cases = []
    parent_ok = chain_ok = conflict_total = conflict_caught = escalated = unsupported = hops_total = 0
    normal = 0
    costs, lats = [], []
    for g in gold_rows:
        jid, _ = create_job("ownership_research", {"address": g["address"]})
        t0 = time.perf_counter()
        try:
            run_job(jid)
        except Exception as exc:
            print(f"  {g['address']}: job error {exc}", file=sys.stderr)
        lats.append(time.perf_counter() - t0)
        j = _job(jid)
        costs.append(j["cost"])
        chain = j["result"].get("chain", {})
        hops = [h["entity"] for h in chain.get("hops", [])]
        reasons = j["result"].get("escalation_reasons", [])
        unsupported += sum("hops without a source" in r for r in reasons)
        hops_total += max(len(hops), 1)
        is_esc = j["status"] == "awaiting_review"
        escalated += is_esc
        if g["expect_escalation"]:
            conflict_total += 1
            conflict_caught += is_esc
            ok_parent = ok_chain = is_esc
        else:
            normal += 1
            ok_parent = (chain.get("parent_company") or "").lower() == g["parent_company"].lower()
            ok_chain = [h.lower() for h in hops] == [h.lower() for h in g["chain"]]
            parent_ok += ok_parent
            chain_ok += ok_chain
        cases.append(
            {
                "address": g["address"],
                "status": j["status"],
                "gold": g["chain"],
                "pred": hops,
                "parent_ok": ok_parent,
                "chain_ok": ok_chain,
                "reasons": reasons,
            }
        )
    n = len(gold_rows)
    metrics = {
        "cases": n,
        "final_parent_accuracy": parent_ok / normal if normal else 0.0,
        "ownership_chain_accuracy": chain_ok / normal if normal else 0.0,
        "conflict_escalation_recall": conflict_caught / conflict_total if conflict_total else 1.0,
        "unsupported_hop_rate": unsupported / hops_total if hops_total else 0.0,
        "escalation_rate": escalated / n,
        "cost_per_job_usd": sum(costs) / n,
        "p95_latency_s": p95(lats),
    }
    return metrics, cases


# ----------------------------------------------------------------------------- data quality
def eval_dq() -> tuple[dict, list[dict]]:
    gold = load_jsonl(DATASETS / "dq_gold.jsonl")
    jid, _ = create_job("data_quality", {"source": "seed"})
    t0 = time.perf_counter()
    run_job(jid)
    elapsed = time.perf_counter() - t0
    j = _job(jid)
    findings = j["result"].get("findings", [])
    norm = {"rent_range": "rent_10x"}
    pred = {(f["comp_id"], norm.get(f["error"], f["error"])) for f in findings}
    gold_set = {(g["comp_id"], g["error"]) for g in gold}
    precision, recall = precision_recall(pred, gold_set)
    per_type = {}
    for t in sorted({e for _, e in gold_set}):
        p_t = {x for x in pred if x[1] == t}
        g_t = {x for x in gold_set if x[1] == t}
        per_type[t] = dict(zip(("precision", "recall"), precision_recall(p_t, g_t), strict=True))
    with session_scope() as s:
        rows = s.query(LeaseCompRow).filter_by(source="seed").count()
    metrics = {
        "rows_scanned": rows,
        "injected_errors": len(gold_set),
        "findings": len(pred),
        "error_detection_precision": precision,
        "error_detection_recall": recall,
        "fixes_proposed": sum(1 for f in findings if f.get("fix")),
        "batch_latency_s": elapsed,
        "cost_per_job_usd": j["cost"],
        **{f"{t}_{k}": v for t, d in per_type.items() for k, v in d.items()},
    }
    cases = [{"missed": sorted(gold_set - pred)}, {"false_positives": sorted(pred - gold_set)}]
    return metrics, cases


# ----------------------------------------------------------------------------- rag
FIELD_QUESTIONS = {
    "base_rent_psf": "What base rent per square foot does {t} pay?",
    "free_rent_months": "How many months of free rent abatement does {t} get?",
    "ti_allowance_psf": "What tenant improvement allowance does {t} receive?",
    "term_months": "How long is the lease term for {t}?",
    "rentable_sf": "How many rentable square feet does {t} lease?",
}


def _answer_strings(field: str, g: dict) -> list[str]:
    v = g[field]
    rsf = g["rentable_sf"]
    if field == "base_rent_psf":
        return [f"{v:,.2f}", f"${v:g} ", f"{v * rsf / 12:,.2f}"]
    if field == "ti_allowance_psf":
        return [f"${v:,.2f} per", f"{v * rsf:,.2f}", f"${v:g} TI"]
    if field == "free_rent_months":
        n = int(v)
        return [
            f"({n}) months of",
            f"receive {n} months",
            f"Free Rent: {n} months",
            f"{n} mo free",
            f"({n}) months of base",
        ]
    if field == "term_months":
        y = int(v) // 12
        return [f"({y}) years", f"{int(v)} months", f"{y} yrs"]
    return [f"{v:,}", f"{v / 1000:g}k"]


def eval_rag(n_questions: int = 50) -> tuple[dict, list[dict]]:
    import random

    from cre.tools.documents import search_documents

    gold_rows = [g for g in load_jsonl(DATASETS / "lease_gold.jsonl") if g["split"] == "eval"]
    docs = {}
    for g in gold_rows:
        docs[g["id"]] = ingest_document(ROOT / g["file"]).doc_id
    rng = random.Random(3)
    questions = []
    counts: dict[str, int] = {}
    for g in gold_rows:
        counts[g["gold"]["tenant"]] = counts.get(g["gold"]["tenant"], 0) + 1
    # a question names the tenant, so only tenants unique in the corpus have one right answer
    unique = [g for g in gold_rows if counts[g["gold"]["tenant"]] == 1]
    for g in rng.sample(unique, len(unique)):
        options = [f for f in FIELD_QUESTIONS if g["gold"].get(f)]
        f = rng.choice(options)
        questions.append(
            {
                "q": FIELD_QUESTIONS[f].format(t=g["gold"]["tenant"]),
                "doc_id": docs[g["id"]],
                "answers": _answer_strings(f, g["gold"]),
                "field": f,
            }
        )
        if len(questions) >= n_questions:
            break
    metrics: dict[str, float] = {"questions": len(questions)}
    cases = []
    for mode in ["keyword", "vector", "hybrid", "hybrid_rerank"]:
        hits_at5 = 0
        rr = 0.0
        for q in questions:
            hits = search_documents(q["q"], k=5, mode=mode)
            rank = next(
                (
                    i + 1
                    for i, h in enumerate(hits)
                    if h.doc_id == q["doc_id"] and any(a.lower() in h.text.lower() for a in q["answers"])
                ),
                None,
            )
            hits_at5 += rank is not None
            rr += 1 / rank if rank else 0.0
            if mode == "hybrid_rerank":
                cases.append({"q": q["q"], "rank": rank})
        metrics[f"recall_at_5_{mode}"] = hits_at5 / len(questions)
        metrics[f"mrr_{mode}"] = rr / len(questions)
    return metrics, cases


# ----------------------------------------------------------------------------- main
def to_markdown(agent: str, provider: str, metrics: dict, gates: list[dict], meta: dict) -> str:
    lines = [
        f"### {agent} ({provider}{', prompt ' + meta['prompt_version'] if meta.get('prompt_version') else ''})",
        "",
        "| metric | value | gate | |",
        "|---|---|---|---|",
    ]
    gate_map = {g["metric"]: g for g in gates}
    for k, v in metrics.items():
        g = gate_map.get(k)
        rule = ""
        if g:
            rule = (
                " ".join(f"{op} {val}" for op, val in g["rule"].items())
                .replace("min", ">=")
                .replace("max", "<=")
            )
        mark = ("pass" if g["passed"] else "**FAIL**") if g else ""
        val = f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(f"| {k} | {val} | {rule} | {mark} |")
    return "\n".join(lines) + "\n"


def log_langfuse(agent: str, run_name: str, metrics: dict) -> None:  # pragma: no cover - optional
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return
    try:
        from langfuse import get_client

        lf = get_client()
        with lf.start_as_current_observation(
            name=f"eval.{agent}", as_type="evaluator", metadata={"run": run_name}
        ) as obs:
            for k, v in metrics.items():
                if isinstance(v, int | float):
                    lf.score_current_trace(name=k, value=float(v))
            obs.update(output=metrics)
        lf.flush()
    except Exception as exc:
        print(f"langfuse logging skipped: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--agent",
        default="all",
        choices=["all", "lease_extractor", "ownership_researcher", "data_quality", "rag"],
    )
    ap.add_argument(
        "--provider",
        default=os.getenv("CRE_LLM_PROVIDER", "heuristic"),
        choices=["heuristic", "anthropic", "bedrock"],
    )
    ap.add_argument("--prompt-version", default=None, help="override the lease_extractor prompt version")
    ap.add_argument("--model", default=None, help="override the agent model (model comparison runs)")
    ap.add_argument("--limit", type=int, default=None, help="cap cases (CI cost control)")
    ap.add_argument("--split", default="eval", choices=["eval", "dev", "all"])
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args()

    os.environ["CRE_LLM_PROVIDER"] = args.provider
    if args.prompt_version:
        os.environ["CRE_PROMPT_VERSION_LEASE_EXTRACTOR"] = args.prompt_version
    if args.model:
        from cre.agents_spec import load_agent

        for name in ["lease_extractor", "ownership_researcher", "data_quality", "supervisor"]:
            load_agent(name).model = args.model
    seed_all()

    all_gates = yaml.safe_load((ROOT / "evals" / "gates.yaml").read_text())[args.provider]
    agents = (
        ["lease_extractor", "ownership_researcher", "data_quality", "rag"]
        if args.agent == "all"
        else [args.agent]
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary, failed = [], False
    for agent in agents:
        print(f"running {agent} evals ...", file=sys.stderr)
        if agent == "lease_extractor":
            metrics, cases = eval_lease(args.limit, args.split)
        elif agent == "ownership_researcher":
            metrics, cases = eval_ownership(args.limit)
        elif agent == "data_quality":
            metrics, cases = eval_dq()
        else:
            metrics, cases = eval_rag()
        gates = check_gates(metrics, all_gates.get(agent, {}))
        failed |= not all(g["passed"] for g in gates)
        meta = {
            "provider": args.provider,
            "model": args.model,
            "limit": args.limit,
            "prompt_version": args.prompt_version if agent == "lease_extractor" else None,
        }
        tag = f"{agent}-{args.provider}" + (f"-{args.prompt_version}" if meta["prompt_version"] else "")
        (REPORTS / f"{tag}.json").write_text(
            json.dumps(
                {"meta": meta, "metrics": metrics, "gates": gates, "cases": cases}, indent=1, default=str
            )
        )
        log_langfuse(agent, tag, metrics)
        summary.append(to_markdown(agent, args.provider, metrics, gates, meta))
    md = "## Eval results\n\n" + "\n".join(summary)
    (REPORTS / "summary.md").write_text(md)
    print(md)
    if failed and not args.no_gate:
        print("EVAL GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
