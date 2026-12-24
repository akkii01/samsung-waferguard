"""Integration tests for FastAPI Triage Service & Approval Gate (PRD Sec 3.4 & Week 4)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from waferguard.agent.gates import ApprovalGate
from waferguard.api.main import CASES_STORE, app


def test_health_and_triage_html() -> None:
    client = TestClient(app)
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["audit_chain_valid"] is True

    html = client.get("/")
    assert html.status_code == 200
    assert "Samsung WaferGuard" in html.text


def test_approval_gate_blocks_invalid_and_accepts_signed_token() -> None:
    client = TestClient(app)
    case_id = "EXC-2026-1224-9999"
    CASES_STORE[case_id] = {"case_id": case_id, "status": "PENDING_APPROVAL"}

    # Invalid token -> 403 Forbidden (0 unauthorised actions)
    bad = client.post(
        f"/v1/dossiers/{case_id}/approve",
        json={
            "engineer_id": "ENG-42",
            "token": "00000000000000000000",
            "decision": "APPROVED",
            "comment": "Attempt without valid signature",
        },
    )
    assert bad.status_code == 403

    # Valid HMAC-SHA256 signed token -> 200 OK
    valid_token = ApprovalGate.sign_token(case_id, "ENG-42")
    ok = client.post(
        f"/v1/dossiers/{case_id}/approve",
        json={
            "engineer_id": "ENG-42",
            "token": valid_token,
            "decision": "APPROVED",
            "comment": "Verified focus-ring wear; proceed with dry clean.",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["status"] == "APPROVED"