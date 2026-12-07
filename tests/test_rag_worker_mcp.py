import asyncio

from evals.scorers import check_gates, field_correct, is_fabrication, precision_recall

from cre.db import Job, session_scope
from cre.graphs.runner import create_job
from cre.rag.chunking import chunk_document
from cre.tools.documents import ingest_document, search_documents
from cre.worker import claim_next, process
from tests.conftest import FORMAL_PAGES


def test_section_chunks_and_cited_search(make_pdf):
    doc = ingest_document(make_pdf(FORMAL_PAGES))
    sections = {c.section for c in chunk_document(doc)}
    assert {"PREMISES", "BASE RENT", "FREE RENT"} <= sections
    hits = search_documents("free rent abatement months", k=3, doc_id=doc.doc_id)
    assert hits[0].page == 3 and "abated" in hits[0].text
    for mode in ("keyword", "vector", "hybrid"):
        assert search_documents("base rent", k=2, mode=mode)


def test_worker_claims_each_job_once():
    jid, _ = create_job("ownership_research", {"address": "1310 Park Avenue"})
    assert claim_next() == jid
    assert claim_next() is None  # already running
    process(jid)
    with session_scope() as s:
        job = s.get(Job, jid)
        assert job.status == "succeeded" and job.attempts == 1


def test_worker_marks_failed_after_max_attempts():
    jid, _ = create_job("lease_extraction", {"path": "/does/not/exist.pdf"})
    for _ in range(3):
        assert claim_next() == jid
        process(jid)
    with session_scope() as s:
        assert s.get(Job, jid).status == "failed"
    assert claim_next() is None


def test_mcp_server_exposes_tools():
    from cre.mcp_server.server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {
        "search_documents",
        "parse_document",
        "lookup_property",
        "match_address",
        "lookup_entity",
        "propose_writeback",
        "apply_writeback",
    } <= names


def test_scorers():
    assert field_correct("base_rent_psf", 80.0, 80.5)
    assert not field_correct("base_rent_psf", 80.0, 82.0)
    assert field_correct("free_rent_months", None, None)
    assert not field_correct("free_rent_months", None, 3)
    assert field_correct("lease_type", "gross", "full service gross")
    assert is_fabrication("ti_allowance_psf", None, 50.0, True)
    assert is_fabrication("tenant", "Acme", "Acme", False)
    assert precision_recall({1, 2}, {2, 3}) == (0.5, 0.5)
    gates = check_gates({"a": 0.9, "b": 0.2}, {"a": {"min": 0.8}, "b": {"max": 0.1}})
    assert [g["passed"] for g in gates] == [True, False]
