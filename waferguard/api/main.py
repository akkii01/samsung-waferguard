"""FastAPI Triage Service with SSE Stream, Human Approval Gate & HTML UI (PRD Sec 3.4)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from typing import Any, AsyncIterator

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from waferguard.agent.gates import ApprovalGate
from waferguard.agent.graph import run_investigation
from waferguard.agent.tools import get_runtime
from waferguard.config import get_settings
from waferguard.core.audit import HashChainAuditLog


class ExcursionRequest(BaseModel):
    lot_id: str
    wafer_ids: list[str] = Field(min_length=1)
    detected_at_tool: str = "INSP-11"
    detected_ts: str = ""


class ApprovalRequest(BaseModel):
    engineer_id: str = Field(min_length=2)
    token: str = Field(min_length=16)
    decision: str = Field(pattern="^(APPROVED|REJECTED)$")
    comment: str = ""


CASES_STORE: dict[str, dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Pre-warm model, memmap, telemetry, and RAG index on startup
    get_runtime()
    yield


app = FastAPI(
    title="Samsung WaferGuard Triage API",
    version="1.0.0",
    lifespan=lifespan,
)


async def _execute_case(case_id: str, req: ExcursionRequest) -> None:
    try:
        res = await run_investigation(
            case_id=case_id,
            lot_id=req.lot_id,
            wafer_ids=req.wafer_ids,
            detected_at_tool=req.detected_at_tool,
            detected_ts=req.detected_ts or datetime.now(timezone.utc).isoformat(),
        )
        dossier = res["dossier"]
        CASES_STORE[case_id] = {
            "case_id": case_id,
            "status": dossier["status"],
            "signature": {
                "class": res["dominant_signature"],
                "novelty_score": res["vision_summary"]["novelty"]["score"],
                "radial_edge_ratio": res["vision_summary"]["edge_ratio"],
                "gradcam_peak": res["vision_summary"]["gradcam_peak"],
            },
            "root_cause": dossier["d4_root_cause"],
            "falsified": dossier["falsified_hypotheses"],
            "citations": dossier["citations"],
            "recommended_actions": [a["action"] for a in dossier["d3_containment"]],
            "requires_human_approval": True,
            "audit_hash": res["audit_hash"],
            "time_to_triage_s": res["time_to_triage_s"],
            "trace": res["trace"],
            "dossier": dossier,
        }
    except Exception as exc:
        CASES_STORE[case_id] = {"case_id": case_id, "status": "FAILED", "error": str(exc)}


@app.get("/v1/health")
def health() -> dict[str, Any]:
    audit_path = get_settings().artifacts_dir / "audit" / "audit_chain.jsonl"
    chain_ok, records = HashChainAuditLog(audit_path).verify_chain()
    return {
        "status": "ok",
        "service": "waferguard",
        "audit_chain_valid": chain_ok,
        "audit_records": records,
        "active_cases": len(CASES_STORE),
    }


@app.post("/v1/excursions", status_code=202)
async def create_excursion(req: ExcursionRequest, bg: BackgroundTasks) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    case_id = f"EXC-{now.strftime('%Y-%m%d')}-{len(CASES_STORE) + 1:04d}"
    CASES_STORE[case_id] = {"case_id": case_id, "status": "INVESTIGATING"}
    bg.add_task(_execute_case, case_id, req)
    return {
        "case_id": case_id,
        "status": "INVESTIGATING",
        "stream_url": f"/v1/excursions/{case_id}/stream",
    }


@app.get("/v1/excursions/{case_id}")
def get_excursion(case_id: str) -> dict[str, Any]:
    if case_id not in CASES_STORE:
        raise HTTPException(status_code=404, detail="Case not found")
    return CASES_STORE[case_id]


@app.get("/v1/excursions/{case_id}/stream")
async def stream_excursion(case_id: str) -> EventSourceResponse:
    if case_id not in CASES_STORE:
        raise HTTPException(status_code=404, detail="Case not found")

    async def event_gen() -> AsyncIterator[dict[str, str]]:
        for _ in range(60):
            state = CASES_STORE.get(case_id, {})
            yield {"event": "status", "data": json.dumps({"case_id": case_id, "status": state.get("status")})}
            if state.get("status") in {"PENDING_APPROVAL", "APPROVED", "REJECTED", "FAILED"}:
                break
            await asyncio.sleep(0.25)

    return EventSourceResponse(event_gen())


@app.post("/v1/dossiers/{case_id}/approve")
def approve_dossier(case_id: str, req: ApprovalRequest) -> dict[str, Any]:
    if case_id not in CASES_STORE:
        raise HTTPException(status_code=404, detail="Case not found")
    if not ApprovalGate.verify(case_id, req.engineer_id, req.token):
        raise HTTPException(status_code=403, detail="Invalid engineer approval token")

    CASES_STORE[case_id]["status"] = req.decision
    CASES_STORE[case_id]["approved_by"] = req.engineer_id
    CASES_STORE[case_id]["approval_comment"] = req.comment

    audit_log = HashChainAuditLog(get_settings().artifacts_dir / "audit" / "audit_chain.jsonl")
    h = audit_log.append(
        event="human_approval",
        case_id=case_id,
        payload={"engineer_id": req.engineer_id, "decision": req.decision, "comment": req.comment},
    )
    return {"case_id": case_id, "status": req.decision, "audit_hash": h}


@app.get("/", response_class=HTMLResponse)
def triage_ui() -> str:
    """Simple dark HTML triage page (PRD Sec 1.7 & Week 4)."""
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Samsung WaferGuard Triage Console</title>
<style>
body{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;margin:0;padding:24px;}
.card{background:#111827;border:1px solid #1e293b;border-radius:12px;padding:20px;max-width:900px;margin:0 auto;}
h1{color:#38bdf8;margin-top:0;} button{background:#0284c7;color:#fff;border:none;padding:10px 18px;border-radius:8px;cursor:pointer;font-weight:600;}
pre{background:#020617;padding:14px;border-radius:8px;overflow:auto;color:#34d399;}
</style></head><body><div class="card">
<h1>Samsung WaferGuard — Smart Fab Triage Console</h1>
<p>Vision Anomaly Engine (WaferNetHybrid + Grad-CAM) &amp; Hypothesis-Testing Fab Agent</p>
<p>Interactive OpenAPI docs: <a href="/docs" style="color:#38bdf8">/docs</a> | Health: <a href="/v1/health" style="color:#38bdf8">/v1/health</a></p>
<button onclick="checkHealth()">Check Fab Health &amp; Audit Chain</button>
<pre id="out">Click button to inspect live service health...</pre>
<script>
async function checkHealth(){
  const r = await fetch('/v1/health');
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}
</script></div></body></html>"""