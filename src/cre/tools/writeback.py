"""Safe write-backs: agents may only propose; applying needs an approved review task.

* Every proposal carries an idempotency key (hash of record id + change set), so a retried
  agent run returns the existing task instead of creating a duplicate.
* apply_writeback refuses anything not approved, writes at most once per key, and stores
  before/after values, evidence, agent + prompt version and reviewer in audit_log.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from cre.db import AuditLog, LeaseCompRow, OwnershipRecord, ReviewTask, row_to_dict, session_scope, utcnow
from cre.models import ReviewStatus, ToolError, ToolErrorCode

RECORD_TYPES = {"lease_comp", "lease_comp_fix", "ownership"}


def idempotency_key(record_type: str, record_id: str, change_set: dict[str, Any]) -> str:
    payload = json.dumps({"t": record_type, "id": record_id, "c": change_set}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def propose_writeback(
    *,
    record_type: str,
    record_id: str,
    change_set: dict[str, Any],
    evidence: list[dict[str, Any]],
    job_id: str | None = None,
    reason: str | None = None,
    confidence: float | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    prompt_version: str | None = None,
    session: Session | None = None,
) -> ReviewTask:
    """Create (or return the existing) pending review task. Never writes the record itself."""
    if record_type not in RECORD_TYPES:
        raise ToolError(ToolErrorCode.INVALID_INPUT, f"unknown record_type '{record_type}'")
    if not change_set:
        raise ToolError(ToolErrorCode.INVALID_INPUT, "change_set is empty")
    key = idempotency_key(record_type, record_id, change_set)

    def _do(s: Session) -> ReviewTask:
        existing = s.query(ReviewTask).filter_by(idempotency_key=key).one_or_none()
        if existing is not None:
            return existing
        task = ReviewTask(
            job_id=job_id,
            record_type=record_type,
            record_id=record_id,
            change_set=change_set,
            evidence=evidence,
            reason=reason,
            confidence=confidence,
            idempotency_key=key,
            agent_name=agent_name,
            agent_version=agent_version,
            prompt_version=prompt_version,
        )
        s.add(task)
        s.flush()
        return task

    if session is not None:
        return _do(session)
    with session_scope() as s:
        return _do(s)


def decide(
    task_id: str,
    *,
    decision: str,
    reviewer: str,
    note: str | None = None,
    edits: dict[str, Any] | None = None,
) -> ReviewTask:
    """Record a human decision: approve | edit | reject."""
    if decision not in {"approve", "edit", "reject"}:
        raise ToolError(ToolErrorCode.INVALID_INPUT, "decision must be approve, edit or reject")
    with session_scope() as s:
        task = s.get(ReviewTask, task_id)
        if task is None:
            raise ToolError(ToolErrorCode.NOT_FOUND, f"review task {task_id} not found")
        if task.status != ReviewStatus.PENDING:
            raise ToolError(ToolErrorCode.FORBIDDEN, f"review task is already {task.status}")
        task.status = ReviewStatus.REJECTED if decision == "reject" else ReviewStatus.APPROVED
        task.reviewer = reviewer
        task.decision_note = note
        task.decided_at = utcnow()
        if decision == "edit":
            task.edited_change_set = {**task.change_set, **(edits or {})}
        return task


def _coerce(model: Any, values: dict[str, Any]) -> dict[str, Any]:
    cols = {c.name: c for c in model.__table__.columns}
    out = {}
    for k, v in values.items():
        if k not in cols:
            continue
        if v is not None and cols[k].type.python_type is date and isinstance(v, str):
            v = date.fromisoformat(v)
        out[k] = v
    return out


def _apply(s: Session, task: ReviewTask, changes: dict[str, Any]) -> tuple[dict | None, dict]:
    if task.record_type == "lease_comp":
        row = s.get(LeaseCompRow, task.record_id)
        before = row_to_dict(row) if row else None
        if row is None:
            row = LeaseCompRow(id=task.record_id)
            s.add(row)
        for k, v in _coerce(LeaseCompRow, changes).items():
            setattr(row, k, v)
        s.flush()
        return before, row_to_dict(row)
    if task.record_type == "lease_comp_fix":
        row = s.get(LeaseCompRow, task.record_id)
        if row is None:
            raise ToolError(ToolErrorCode.NOT_FOUND, f"lease comp {task.record_id} not found")
        before = row_to_dict(row)
        if changes.get("_action") == "delete_duplicate":
            s.delete(row)
            s.flush()
            return before, {"deleted": True, "duplicate_of": changes.get("duplicate_of")}
        for k, v in _coerce(LeaseCompRow, changes).items():
            setattr(row, k, v)
        s.flush()
        return before, row_to_dict(row)
    if task.record_type == "ownership":
        rec = s.get(OwnershipRecord, task.record_id)
        before = row_to_dict(rec) if rec else None
        if rec is None:
            rec = OwnershipRecord(bbl=task.record_id, chain={})
            s.add(rec)
        rec.chain = changes.get("chain", {})
        rec.parent_company = changes.get("parent_company")
        s.flush()
        return before, row_to_dict(rec)
    raise ToolError(ToolErrorCode.INVALID_INPUT, f"unknown record_type '{task.record_type}'")


def apply_writeback(task_id: str) -> dict[str, Any]:
    """Apply an approved change exactly once and write the audit row."""
    with session_scope() as s:
        task = s.get(ReviewTask, task_id)
        if task is None:
            raise ToolError(ToolErrorCode.NOT_FOUND, f"review task {task_id} not found")
        prior = s.query(AuditLog).filter_by(idempotency_key=task.idempotency_key).one_or_none()
        if prior is not None or task.status == ReviewStatus.APPLIED:
            return {
                "status": "already_applied",
                "audit_id": prior.id if prior else None,
                "record_id": task.record_id,
            }
        if task.status != ReviewStatus.APPROVED:
            raise ToolError(ToolErrorCode.FORBIDDEN, f"review task is {task.status}; approval required")
        changes = task.edited_change_set or task.change_set
        before, after = _apply(s, task, changes)
        audit = AuditLog(
            record_type=task.record_type,
            record_id=task.record_id,
            action="update" if before else "create",
            before=before,
            after=after,
            evidence=task.evidence,
            agent_name=task.agent_name,
            agent_version=task.agent_version,
            prompt_version=task.prompt_version,
            reviewer=task.reviewer,
            review_task_id=task.id,
            idempotency_key=task.idempotency_key,
        )
        s.add(audit)
        task.status = ReviewStatus.APPLIED
        s.flush()
        return {"status": "applied", "audit_id": audit.id, "record_id": task.record_id, "after": after}
