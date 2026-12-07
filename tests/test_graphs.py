from cre.db import AuditLog, Job, LeaseCompRow, OwnershipRecord, ReviewTask, session_scope
from cre.graphs.runner import create_job, resume_job, run_job
from cre.tools.documents import ingest_document
from cre.tools.writeback import decide
from tests.conftest import FORMAL_PAGES


def test_lease_auto_approves_when_every_citation_verifies(make_pdf):
    doc = ingest_document(make_pdf(FORMAL_PAGES))
    jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
    out = run_job(jid)
    assert out["status"] == "succeeded"
    comp = out["result"]["comp"]
    assert comp["tenant"] == "Acme Analytics"
    assert comp["bbl"] == "1012000036"
    assert comp["base_rent_psf"] == 80.0 and comp["term_months"] == 120
    assert comp["free_rent_months"] == 6 and comp["ti_allowance_psf"] == 60.0
    assert comp["net_effective_rent_psf"] == 70.0
    assert all(c["verified"] for c in comp["citations"].values())
    with session_scope() as s:
        row = s.get(LeaseCompRow, out["result"]["comp_id"])
        assert row is not None and row.rentable_sf == 20000
        assert s.query(AuditLog).filter_by(record_id=row.id).count() == 1
    spans = [sp["name"] for sp in out["result"]["trace"]]
    assert {"parse_document", "extract", "verify_citations", "match_address", "apply_writeback"} <= set(spans)


def test_missing_clause_is_not_found_not_invented(make_pdf):
    pages = [FORMAL_PAGES[0], FORMAL_PAGES[1], ["Signature page."]]  # no free rent, no TI
    doc = ingest_document(make_pdf(pages))
    jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
    comp = run_job(jid)["result"]["comp"]
    assert comp["free_rent_months"] is None and comp["ti_allowance_psf"] is None


def test_unknown_format_escalates_then_resumes_after_review(make_pdf):
    loi = [
        [
            "LETTER OF INTENT",
            "On behalf of Zeta Labs we propose 9,000 square feet of rentable area at "
            "1310 Park Avenue for Five (5) years at $70.00 per RSF per year.",
        ]
    ]
    doc = ingest_document(make_pdf(loi, "loi.pdf"))
    jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
    out = run_job(jid)
    assert out["status"] == "awaiting_review"
    assert out["result"]["escalation_reasons"]
    task_id = out["result"]["review_task_id"]
    with session_scope() as s:
        assert s.get(ReviewTask, task_id).status == "pending"
        assert s.get(LeaseCompRow, out["result"]["comp_id"]) is None  # nothing written yet

    decide(
        task_id,
        decision="edit",
        reviewer="alice",
        edits={"tenant": "Zeta Labs", "rentable_sf": 9000, "base_rent_psf": 70.0, "term_months": 60},
    )
    resumed = resume_job(jid, {"decision": "edit", "reviewer": "alice"})
    assert resumed["status"] == "succeeded"
    with session_scope() as s:
        row = s.get(LeaseCompRow, out["result"]["comp_id"])
        assert row.tenant == "Zeta Labs" and row.rentable_sf == 9000
        assert s.get(Job, jid).status == "succeeded"


def test_rejected_review_writes_nothing(make_pdf):
    doc = ingest_document(make_pdf([["Random memo about lunch."]], "memo.pdf"))
    jid, _ = create_job("lease_extraction", {"doc_id": doc.doc_id})
    out = run_job(jid)
    decide(out["result"]["review_task_id"], decision="reject", reviewer="bob")
    assert resume_job(jid, {"decision": "reject"})["status"] == "rejected"
    with session_scope() as s:
        assert s.query(LeaseCompRow).filter_by(source="agent").count() == 0


def test_ownership_chain_and_conflict_escalation():
    jid, _ = create_job("ownership_research", {"address": "1310 Park Avenue"})
    out = run_job(jid)
    chain = out["result"]["chain"]
    assert out["status"] == "succeeded"
    assert chain["parent_company"] == "Meridian Tower Partners REIT"
    assert [h["entity"] for h in chain["hops"]][0] == "1310 Park Avenue Fee LLC"
    assert all(h["source"] for h in chain["hops"])
    with session_scope() as s:
        assert s.get(OwnershipRecord, "1012000036").parent_company == "Meridian Tower Partners REIT"

    jid2, _ = create_job("ownership_research", {"address": "866 Broadway"})
    out2 = run_job(jid2)
    assert out2["status"] == "awaiting_review"
    assert any("conflicting" in r for r in out2["result"]["escalation_reasons"])


def test_data_quality_proposes_but_does_not_write():
    with session_scope() as s:
        before = s.query(LeaseCompRow).count()
    jid, _ = create_job("data_quality", {"source": "seed"})
    out = run_job(jid)
    assert out["status"] == "awaiting_review"
    assert set(out["result"]["by_type"]) >= {"duplicate", "rent_10x", "swapped_dates"}
    with session_scope() as s:
        assert s.query(LeaseCompRow).count() == before
        assert s.query(ReviewTask).filter_by(job_id=jid).count() == len(out["result"]["review_task_ids"])


def test_supervisor_routes_free_text_and_explicit_types():
    from cre.graphs.supervisor import classify

    assert classify({"doc_id": "doc_1"}) == "lease_extraction"
    assert classify({"address": "1 Main St"}) == "ownership_research"
    assert classify({"request": "who owns 1310 Park Avenue?"}) == "ownership_research"
    assert classify({"request": "find duplicate comps"}) == "data_quality"
    assert classify({"type": "data_quality", "address": "x"}) == "data_quality"
