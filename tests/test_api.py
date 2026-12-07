import pytest
from fastapi.testclient import TestClient

from cre.seed import create_api_key
from tests.conftest import FORMAL_PAGES


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CRE_INLINE_WORKER", "1")
    from cre import config

    config.reset_settings()
    from cre.api.main import app

    return TestClient(app)


@pytest.fixture
def keys():
    return {"submitter": create_api_key("sub", "submitter"), "reviewer": create_api_key("rev", "reviewer")}


def test_auth_required_and_roles(client, keys):
    assert client.get("/healthz").status_code == 200
    assert client.get("/v1/jobs/x").status_code == 401
    assert client.get("/v1/jobs/x", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/v1/reviews", headers={"X-API-Key": keys["submitter"]}).status_code == 403


def test_idempotency_key_required_and_honored(client, keys):
    h = {"X-API-Key": keys["submitter"]}
    assert client.post("/v1/jobs", json={"address": "1310 Park Avenue"}, headers=h).status_code == 400
    h["Idempotency-Key"] = "abc-1"
    a = client.post("/v1/jobs", json={"address": "1310 Park Avenue"}, headers=h).json()
    b = client.post("/v1/jobs", json={"address": "1310 Park Avenue"}, headers=h).json()
    assert a["id"] == b["id"] and a["created"] and not b["created"]
    assert a["type"] == "ownership_research"


def test_end_to_end_upload_review_audit(client, keys, make_pdf):
    sub = {"X-API-Key": keys["submitter"]}
    rev = {"X-API-Key": keys["reviewer"]}
    loi = [["LETTER OF INTENT", "On behalf of Zeta Labs we propose 9,000 square feet at 1310 Park Avenue."]]
    with make_pdf(loi, "loi.pdf").open("rb") as f:
        doc = client.post(
            "/v1/documents", files={"file": ("loi.pdf", f, "application/pdf")}, headers=sub
        ).json()
    job = client.post(
        "/v1/jobs",
        json={"type": "lease_extraction", "doc_id": doc["doc_id"]},
        headers={**sub, "Idempotency-Key": "k1"},
    ).json()
    job = client.get(f"/v1/jobs/{job['id']}", headers=sub).json()
    assert job["status"] == "awaiting_review"
    pending = client.get("/v1/reviews?status=pending", headers=rev).json()
    task = next(t for t in pending if t["job_id"] == job["id"])
    assert (
        client.post(
            f"/v1/reviews/{task['id']}/decision", json={"decision": "approve"}, headers=sub
        ).status_code
        == 403
    )
    res = client.post(
        f"/v1/reviews/{task['id']}/decision",
        json={"decision": "edit", "edits": {"tenant": "Zeta Labs", "rentable_sf": 9000}},
        headers=rev,
    ).json()
    assert res["status"] == "applied" and res["job"]["status"] == "succeeded"
    comp = client.get(f"/v1/comps/{task['record_id']}", headers=sub).json()
    assert comp["tenant"] == "Zeta Labs"
    audit = client.get(f"/v1/audit?record_id={task['record_id']}", headers=rev).json()
    assert len(audit) == 1 and audit[0]["reviewer"] == "rev"
    assert (
        client.post(
            f"/v1/reviews/{task['id']}/decision", json={"decision": "approve"}, headers=rev
        ).status_code
        == 409
    )


def test_auto_approved_lease(client, keys, make_pdf):
    sub = {"X-API-Key": keys["submitter"]}
    with make_pdf(FORMAL_PAGES).open("rb") as f:
        doc = client.post(
            "/v1/documents", files={"file": ("lease.pdf", f, "application/pdf")}, headers=sub
        ).json()
    job = client.post(
        "/v1/jobs", json={"doc_id": doc["doc_id"]}, headers={**sub, "Idempotency-Key": "k2"}
    ).json()
    job = client.get(f"/v1/jobs/{job['id']}", headers=sub).json()
    assert job["status"] == "succeeded"
    assert job["result"]["comp"]["base_rent_psf"] == 80.0
