# CRE Intelligence

A multi-agent system that turns three manual commercial real estate (CRE) data jobs into
**reviewed, cited, automated workflows**:

| Workflow | In | Out | Agent pattern |
|---|---|---|---|
| **Lease comp extraction** | lease PDF, term sheet, LOI or broker email | structured lease comp (tenant, RSF, rent, term, free rent, TI, NER), every field cited to a page and quote | extract → reflect (code-verified citations) |
| **Ownership research** | address or BBL | deed → owning LLC → managing members → parent company, a source on every hop | ReAct with step and cost caps |
| **Data quality sweep** | stored comps | duplicates, impossible values, address/BBL mismatches, with proposed fixes | plan-and-execute |

Agents never write data directly. They **propose** changes; high-confidence results are
auto-approved, and everything else pauses in a **human review queue**. Every write is
idempotent and audited. That includes before and after values, evidence, agent version, prompt version and reviewer.

```bash
docker compose up --build        # API :8000, review UI :8501, Postgres + pgvector
# or, no Docker:
pip install -e ".[dev]" && cre seed && pytest
```

## Results

Measured with `python evals/run_evals.py --agent all` (offline provider, no API key needed;
reproducible in CI). All numbers are on **synthetic** data. See [Honest scope](#honest-scope).

**Lease extraction** (100 held-out eval documents, 7 formats, 33 with missing clauses)

| Metric | Offline baseline | Gate |
|---|---|---|
| Field accuracy (10 fields, ±1% numeric) | **84.3%** | ≥ 82% |
| … on the 5 formats the baseline was written against | 100% | |
| … on 2 **held-out** formats (letter of intent, OCR-noisy scan) | **43.9%** | |
| Citation validity (quote found on cited page, checked in code) | 100% | ≥ 98% |
| Fabricated evidence rate | 0.0% | ≤ 1% |
| Fabrication on adversarial "clause is absent" fields | 0.0% | |
| Address → BBL match accuracy | 86% | ≥ 84% |
| Escalated to human review | 25% | |
| **Silent error rate** (auto-approved but wrong) | **0.0%** | ≤ 2% |

The key result is the last row. The rule-based baseline fails on formats it has never seen.
The verification step catches those failures and sends them to review, so no wrong comp is
auto-approved. That held-out gap is what the Claude-backed extractor is for
(`CRE_LLM_PROVIDER=anthropic`). Its gates are stricter (≥ 90% accuracy, ≤ $0.05/job, p95 ≤ 30 s).

**Ownership research** (60 buildings, 4 with conflicting same-day deeds): final parent correct
**100%**, full chain correct **100%**, conflicts escalated **4/4**, hops without a verifiable source **0**.

**Data quality** (512 comps, 60 injected errors of 5 types): precision **100%**, recall **100%**.

**Retrieval experiment** (50 questions over 100 documents, corpus-wide):

| Retriever | Recall@5 | MRR |
|---|---|---|
| Keyword (BM25) | **0.82** | 0.53 |
| Vector (offline hashing embedder) | 0.36 | 0.30 |
| Hybrid (BM25 + vector, RRF) | 0.52 | 0.36 |
| Hybrid + rerank | 0.76 | **0.69** |

What I learned: section-level chunks lost the tenant name. Adding contextual chunk headers
took hybrid + rerank recall@5 from 0.18 to 0.56. IDF-weighted reranking, plus dropping questions
whose tenant name appears in more than one document, brought it to 0.76. With the dependency-free hashing embedder, vectors add
noise. RRF fusion is worse than keyword alone, and reranking recovers ranking quality (best MRR)
but not recall. Next step: rerun with `CRE_EMBEDDINGS=bge-small`.

Two bugs that the tests and evals caught along the way, both now covered by tests:
- The fuzzy quote matcher accepted `$95.00` as a match for `$80.00` (95% string similarity). Fuzzy matching now forgives OCR noise in words but requires every number to match exactly.
- The duplicate check flagged the original instead of the copy whenever two rows had the same timestamp.

## Demo

```bash
docker compose up --build
scripts/demo.sh data/generated/leases/lease_001.pdf   # auto-approved term sheet
scripts/demo.sh data/generated/leases/lease_005.pdf   # held-out LOI -> escalated -> reviewer approves
open http://localhost:8501                            # review queue (key: dev-admin-key)
```

The demo uploads a lease, a worker runs the graph, low-confidence results wait in the review
queue, and the reviewer's decision resumes the paused graph (`interrupt()` /
`Command(resume=...)`). It then prints the audit trail.

## Architecture

```mermaid
flowchart LR
  C[Client / Review UI] -->|API key, Idempotency-Key| API[FastAPI]
  API --> Q[(Postgres<br/>jobs queue)]
  W[Worker<br/>FOR UPDATE SKIP LOCKED] --> Q
  W --> S{Supervisor<br/>router}
  S --> L[Lease extractor<br/>extract → verify → normalize]
  S --> O[Ownership researcher<br/>ReAct, capped]
  S --> D[Data quality<br/>plan → execute]
  L & O & D --> T[MCP tools<br/>search · parse · property · address<br/>deeds · entities · SEC · write-back]
  L & O & D --> R{Review gate}
  R -->|confidence ≥ 0.9, all citations verified| A[apply_writeback<br/>idempotent + audit_log]
  R -->|otherwise: interrupt| H[Human review queue] -->|decision resumes graph| A
  W -.checkpoints.-> CP[(LangGraph<br/>Postgres checkpointer)]
  L & O & D -.spans, cost, scores.-> LF[Langfuse]
```

| Layer | Choice |
|---|---|
| Orchestration | LangGraph: supervisor + 3 subgraphs, Postgres/SQLite checkpointer, `interrupt()` for human review |
| Tools | One MCP server (`cre mcp`) exposing 9 tools; the same functions the agents call, so it also works from Claude Desktop |
| LLM | Claude via the Anthropic API or Amazon Bedrock (`src/cre/llm`), structured outputs, per-model cost tracking, server-side refusal fallback; an offline `heuristic` provider for CI and tests |
| Retrieval | Section-aware chunking with contextual headers, BM25 + vectors fused with RRF, reranker, `[doc_id:page]` citations |
| Data | PostgreSQL 16 (pgvector image) / SQLite; comps, chunks, queue, review tasks, audit log in one DB |
| API | FastAPI + Pydantic v2; hashed API keys with roles (submitter / reviewer / admin) |
| Evals | Gold sets + scorers in `evals/`, gates in `evals/gates.yaml`, optional Langfuse logging |
| CI/CD | GitHub Actions: lint, mypy, tests (incl. a Postgres smoke test), eval gate with PR comment, image release + prompt promotion, manual rollback |

### Reliability features
- **Safe write-backs.** Agents can only `propose_writeback`. Each proposal has an idempotency key (a hash of record ID + change set), so a retried run returns the same review task. `apply_writeback` refuses anything not approved, writes at most once, and logs before and after values, evidence, agent and prompt version, and reviewer.
- **Citations are checked by code, not by the model.** Each quote must appear on its cited page, and the value must appear inside the quote. Failed fields go back to the extractor once with the failure as feedback (reflection).
- **Numbers are computed in code.** Monthly vs. annual rent, totals vs. per-RSF, `12k RSF`, `ten (10) years` and net effective rent are all normalized in `normalize.py`, never by the LLM.
- **Escalation rules.** A job goes to human review on low confidence, a failed citation, an unmatched address, an implausible value, conflicting deeds, a hop without a source, or a budget or step cap hit.
- **Budgets as code.** `agents/*.yaml` set max steps, tool calls, tokens and dollars per job. The graph stops and escalates when one is hit.
- **Retries and recovery.** Tenacity backoff on rate limits and transient API errors. Checkpointing lets a crashed job resume from its last step. The worker reclaims stale jobs and fails a job after 3 attempts.

### Agents and prompts as code
`agents/lease_extractor.yaml` pins the model, reasoning pattern, tools, budgets, thresholds and
a prompt *label*. `prompts/registry.yaml` maps labels (`production`, `staging`, `previous`)
to versioned prompt files. The eval gate runs on PRs that touch agents, prompts or graphs.
Merging to `main` builds the image and promotes `staging` → `production`, and
`rollback.yml` moves the label back and re-tags the previous image.

## API

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/v1/documents` | submitter | Upload a PDF / .txt / .eml, returns `doc_id` |
| POST | `/v1/jobs` | submitter | Create a job; **`Idempotency-Key` header required**; same key returns the same job |
| GET | `/v1/jobs/{id}` | submitter | Status, result, evidence, cost, trace link |
| GET | `/v1/reviews?status=pending` | reviewer | Review queue |
| POST | `/v1/reviews/{id}/decision` | reviewer | approve / edit / reject; resumes the paused graph |
| GET | `/v1/comps/{id}` | submitter | Approved lease comp with citations |
| GET | `/v1/audit?record_id=` | reviewer | Change history |
| GET | `/healthz` | none | Liveness |

## Data

Real lease comps are not public, so lease extraction runs on **generated documents**
(`scripts/generate_leases.py`). There are 150 of them: 7 formats, including an amendment that changes the
rent, monthly-only rent, dollar-total TI, broker emails, and two held-out formats. 33 documents
leave out free rent and/or TI, so a correct answer is "not found".

The bundled property, deed, entity and SEC files in `data/sample/` are **synthetic** and shaped
like PLUTO, ACRIS, NY DOS and EDGAR. They use real Manhattan street names, but the BBLs, owners and
companies are invented. `scripts/load_pluto.py` pulls real Manhattan office lots from NYC Open
Data, and the tool interfaces are written so they can point at the live sources.

## Honest scope

- All results above use the **offline provider**, a regex extractor and a scripted ReAct policy. They run the same graphs, tools, checks and caps, but they are not an LLM. The Claude code paths (`ClaudeLeaseExtractor`, `ClaudeOwnershipPolicy`, LLM planning and routing) are implemented, but **no Claude baseline has been measured yet**: `python evals/run_evals.py --provider anthropic` produces it.
- The data is synthetic and the scale is small (60 buildings, 150 documents, 512 comps). The ownership and DQ scores are high because the gold sets were generated with the same structure the tools read. They test the plumbing (caps, escalation, idempotency), not research skill.
- The retriever is in-process (BM25 + hashing embedder). The Postgres + pgvector HNSW index is the planned production backend. OCR for image-only scans (docling / Textract) is detected (`needs_ocr`) but not wired in.
- Langfuse tracing and prompt sync are implemented against the v3+ SDK and turn on when keys are set. Without keys, spans are stored with each job. The Bedrock AgentCore deploy is not done.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,ui]"
cre seed                                   # tables + sample data (SQLite by default)
python scripts/generate_leases.py          # 150 synthetic leases + gold labels
pytest && ruff check . && mypy             # 37 tests
python evals/run_evals.py --agent all      # evals + gates (exit 1 on failure)

cre run data/generated/leases/lease_000.pdf        # one lease job inline
cre run "1310 Park Avenue" --ownership             # one ownership job
cre run dq                                         # data quality sweep
cre api & cre worker                               # API + queue worker
cre mcp                                            # MCP server (stdio) for Claude Desktop

# with Claude
export CRE_LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=...      # or: bedrock + AWS credentials
python evals/run_evals.py --agent lease_extractor --limit 40 --prompt-version v2
python evals/run_evals.py --agent lease_extractor --limit 40 --model claude-haiku-5-5   # model comparison
```

Claude Desktop config for the MCP server:

```json
{"mcpServers": {"cre": {"command": "/path/to/.venv/bin/cre", "args": ["mcp"],
  "env": {"DATABASE_URL": "sqlite:////path/to/cre.db"}}}}
```

Repository layout:

```
agents/            agent specs (model, pattern, tools, budgets, thresholds)
prompts/           versioned prompts + label registry
src/cre/graphs/    supervisor, lease, ownership, data_quality, runner, review gate
src/cre/tools/     address, properties, ownership, documents, writeback
src/cre/rag/       chunking, embeddings, hybrid search + rerank
src/cre/api/       FastAPI app
src/cre/mcp_server MCP server
evals/             gold sets, scorers, gates, runner, reports
scripts/           data generators, PLUTO loader, prompt promotion, demo
ui/                Streamlit review queue
docs/              design notes
```

License: MIT.
