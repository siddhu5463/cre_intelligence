"""REST API: API-key auth with roles, idempotent job creation, review queue, comps and audit log."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from cre import __version__
from cre.config import get_settings
from cre.db import (
    ApiKey,
    AuditLog,
    Job,
    LeaseCompRow,
    ReviewTask,
    hash_key,
    init_db,
    row_to_dict,
    session_scope,
)
from cre.graphs.runner import create_job, resume_job, run_job
from cre.models import JobStatus, JobType, ReviewStatus, ToolError
from cre.tools.documents import ingest_document
from cre.tools.writeback import apply_writeback, decide

ROLE_RANK = {"submitter": 1, "reviewer": 2, "admin": 3}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    admin = get_settings().bootstrap_admin_key
    if admin:
        from cre.seed import create_api_key

        create_api_key("bootstrap-admin", "admin", admin)
    yield


app = FastAPI(
    title="CRE Intelligence API",
    version=__version__,
    lifespan=lifespan,
    description="Submit CRE data jobs, review agent proposals, read approved comps and the audit log.",
)


class Principal(BaseModel):
    name: str
    role: str


def principal(x_api_key: Annotated[str | None, Header()] = None) -> Principal:
    if not x_api_key:
        raise HTTPException(401, "missing X-API-Key header")
    with session_scope() as s:
        key = s.query(ApiKey).filter_by(key_hash=hash_key(x_api_key)).one_or_none()
        if key is None:
            raise HTTPException(401, "invalid API key")
        return Principal(name=key.name, role=key.role)


def require(role: str):
    def dep(p: Principal = Depends(principal)) -> Principal:
        if ROLE_RANK[p.role] < ROLE_RANK[role]:
            raise HTTPException(403, f"requires role '{role}' or higher")
        return p

    return dep


class JobRequest(BaseModel):
    type: JobType | None = Field(None, description="Omit to let the supervisor route the job")
    doc_id: str | None = None
    address: str | None = None
    bbl: str | None = None
    source: str | None = Field(None, description="data_quality: which comps to scan (e.g. 'seed')")
    limit: int | None = None
    request: str | None = Field(None, description="Free-text request, routed by the supervisor")


class DecisionRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    note: str | None = None
    edits: dict[str, Any] | None = None


def _job_out(job: Job) -> dict[str, Any]:
    out = row_to_dict(job)
    out.pop("locked_at", None)
    return out


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/v1/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), p: Principal = Depends(require("submitter"))) -> dict:
    suffix = Path(file.filename or "upload.pdf").suffix.lower()
    if suffix not in {".pdf", ".txt", ".eml"}:
        raise HTTPException(415, "only .pdf, .txt and .eml are supported")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (file.filename or f"upload{suffix}")
        with path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        doc = ingest_document(path)
    return {"doc_id": doc.doc_id, "filename": doc.filename, "pages": len(doc.pages)}


@app.post("/v1/jobs", status_code=202)
def create(
    req: JobRequest,
    background: BackgroundTasks,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    p: Principal = Depends(require("submitter")),
) -> dict:
    if not idempotency_key:
        raise HTTPException(400, "Idempotency-Key header is required")
    inp = req.model_dump(exclude_none=True)
    job_type = inp.pop("type", None)
    if job_type is None:
        from cre.graphs.supervisor import classify

        job_type = classify(inp) or "auto"
    scoped_key = hashlib.sha256(f"{p.name}:{idempotency_key}".encode()).hexdigest()
    job_id, created = create_job(str(job_type), inp, scoped_key, submitted_by=p.name)
    if created and get_settings().inline_worker:
        background.add_task(_run_inline, job_id)
    with session_scope() as s:
        new_job = s.get(Job, job_id)
        assert new_job is not None
        out = _job_out(new_job)
    out["created"] = created
    return out


def _run_inline(job_id: str) -> None:
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        job.status = JobStatus.RUNNING
        job.attempts += 1
    with suppress(Exception):  # the error is stored on the job
        run_job(job_id)


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, include_trace: bool = False, p: Principal = Depends(require("submitter"))) -> dict:
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        out = _job_out(job)
    if not include_trace and out.get("result"):
        out["result"] = {k: v for k, v in out["result"].items() if k != "trace"}
    return out


@app.get("/v1/reviews")
def list_reviews(
    status: str = Query("pending"),
    limit: int = Query(50, le=500),
    p: Principal = Depends(require("reviewer")),
) -> list[dict]:
    with session_scope() as s:
        rows = s.query(ReviewTask).filter_by(status=status).order_by(ReviewTask.created_at).limit(limit).all()
        return [row_to_dict(r) for r in rows]


@app.get("/v1/reviews/{task_id}")
def get_review(task_id: str, p: Principal = Depends(require("reviewer"))) -> dict:
    with session_scope() as s:
        task = s.get(ReviewTask, task_id)
        if task is None:
            raise HTTPException(404, "review task not found")
        return row_to_dict(task)


@app.post("/v1/reviews/{task_id}/decision")
def review_decision(task_id: str, req: DecisionRequest, p: Principal = Depends(require("reviewer"))) -> dict:
    try:
        task = decide(task_id, decision=req.decision, reviewer=p.name, note=req.note, edits=req.edits)
    except ToolError as exc:
        raise HTTPException(409 if exc.code == "FORBIDDEN" else 404, exc.message) from exc
    with session_scope() as s:
        job = s.get(Job, task.job_id) if task.job_id else None
        paused = (
            job is not None and job.status == JobStatus.AWAITING_REVIEW and job.type != JobType.DATA_QUALITY
        )
        job_id = job.id if job else None
    result: dict[str, Any] = {"review_task_id": task_id, "status": task.status}
    if paused and job_id:
        # resumes the paused graph with Command(resume=decision); the graph applies the write
        out = resume_job(job_id, {"decision": req.decision, "reviewer": p.name, "note": req.note})
        result["job"] = {"id": job_id, "status": out["status"]}
    elif task.status == ReviewStatus.APPROVED:
        result["writeback"] = apply_writeback(task_id)
        if job_id:
            _maybe_close_batch(job_id)
    elif job_id:
        _maybe_close_batch(job_id)
    with session_scope() as s:
        final = s.get(ReviewTask, task_id)
        result["status"] = final.status if final else None
    return result


def _maybe_close_batch(job_id: str) -> None:
    """A data-quality job is done once none of its review tasks are pending."""
    with session_scope() as s:
        job = s.get(Job, job_id)
        if job is None or job.type != JobType.DATA_QUALITY:
            return
        pending = s.query(ReviewTask).filter_by(job_id=job_id, status=ReviewStatus.PENDING).count()
        if pending == 0:
            job.status = JobStatus.SUCCEEDED


@app.get("/v1/comps/{comp_id}")
def get_comp(comp_id: str, p: Principal = Depends(require("submitter"))) -> dict:
    with session_scope() as s:
        comp = s.get(LeaseCompRow, comp_id)
        if comp is None:
            raise HTTPException(404, "comp not found (only approved comps are stored)")
        return row_to_dict(comp)


@app.get("/v1/audit")
def audit(record_id: str, p: Principal = Depends(require("reviewer"))) -> list[dict]:
    with session_scope() as s:
        rows = s.query(AuditLog).filter_by(record_id=record_id).order_by(AuditLog.id).all()
        return [row_to_dict(r) for r in rows]
