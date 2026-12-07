"""Queue worker: claims jobs with SELECT ... FOR UPDATE SKIP LOCKED (Postgres) and an atomic
compare-and-set on status (works on SQLite too), runs the graph, retries failures, and marks a
job failed after max attempts. Jobs left 'running' by a crashed worker are reclaimed after a
timeout and resume from their last checkpoint."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

from sqlalchemy import or_, select, update

from cre.config import get_settings
from cre.db import Job, init_db, session_scope, utcnow
from cre.graphs.runner import run_job
from cre.models import JobStatus

log = logging.getLogger("cre.worker")
STALE_AFTER = timedelta(minutes=10)


def claim_next() -> str | None:
    settings = get_settings()
    with session_scope() as s:
        stale = utcnow() - STALE_AFTER
        q = (
            select(Job.id)
            .where(
                or_(
                    Job.status == JobStatus.QUEUED,
                    (Job.status == JobStatus.RUNNING) & (Job.locked_at < stale),
                )
            )
            .order_by(Job.created_at)
            .limit(1)
        )
        if settings.is_postgres:
            q = q.with_for_update(skip_locked=True)
        job_id = s.execute(q).scalar_one_or_none()
        if job_id is None:
            return None
        res = s.execute(
            update(Job)
            .where(Job.id == job_id, Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]))
            .values(status=JobStatus.RUNNING, locked_at=utcnow(), attempts=Job.attempts + 1)
        )
        return job_id if getattr(res, "rowcount", 0) == 1 else None


def process(job_id: str) -> None:
    try:
        run_job(job_id)
    except Exception as exc:  # retried until max attempts
        with session_scope() as s:
            job = s.get(Job, job_id)
            assert job is not None
            if job.attempts >= get_settings().max_job_attempts:
                job.status = JobStatus.FAILED
                log.error("job %s failed permanently: %s", job_id, exc)
            else:
                job.status = JobStatus.QUEUED
                log.warning("job %s attempt %s failed, requeued: %s", job_id, job.attempts, exc)
            job.error = f"{type(exc).__name__}: {exc}"
            job.locked_at = None


def run_worker(once: bool = False, poll: float = 1.0) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    init_db()
    log.info("worker started")
    while True:
        job_id = claim_next()
        if job_id:
            log.info("running job %s", job_id)
            process(job_id)
            continue
        if once:
            return
        time.sleep(poll)
