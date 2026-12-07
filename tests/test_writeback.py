import pytest

from cre.db import AuditLog, LeaseCompRow, session_scope
from cre.models import ToolError
from cre.tools.writeback import apply_writeback, decide, propose_writeback


def _propose(**kw):
    return propose_writeback(
        record_type="lease_comp",
        record_id="comp_x",
        change_set={"tenant": "Acme", "rentable_sf": 100},
        evidence=[{"field": "tenant", "page": 1}],
        agent_name="test",
        **kw,
    )


def test_propose_is_idempotent_and_never_writes():
    a, b = _propose(), _propose()
    assert a.id == b.id
    with session_scope() as s:
        assert s.get(LeaseCompRow, "comp_x") is None


def test_apply_requires_approval():
    t = _propose()
    with pytest.raises(ToolError) as exc:
        apply_writeback(t.id)
    assert exc.value.code == "FORBIDDEN"


def test_apply_once_with_audit_and_edits():
    t = _propose()
    decide(t.id, decision="edit", reviewer="alice", edits={"rentable_sf": 120})
    first = apply_writeback(t.id)
    second = apply_writeback(t.id)
    assert first["status"] == "applied" and second["status"] == "already_applied"
    with session_scope() as s:
        assert s.get(LeaseCompRow, "comp_x").rentable_sf == 120
        audits = s.query(AuditLog).filter_by(record_id="comp_x").all()
        assert len(audits) == 1 and audits[0].reviewer == "alice" and audits[0].before is None


def test_rejected_cannot_be_applied_or_redecided():
    t = _propose()
    decide(t.id, decision="reject", reviewer="bob")
    with pytest.raises(ToolError):
        apply_writeback(t.id)
    with pytest.raises(ToolError):
        decide(t.id, decision="approve", reviewer="bob")
