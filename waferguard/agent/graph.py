"""LangGraph Hypothesis-Testing Agent: OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT."""

from __future__ import annotations

import asyncio
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from waferguard.agent.gates import DOWNSTREAM_MODULES
from waferguard.agent.tools import (
    analyze_wafer_vision_signature,
    draft_8d_containment_dossier,
    get_runtime,
    query_cohorts_concurrent,
    retrieve_fab_sop_and_8d_rag,
)


SIGNATURE_MODULE_PRIOR: dict[str, dict[str, float]] = {
    "Edge-Ring": {"ETCH": 3.0, "CVD": 1.0, "CMP": 0.5, "LITHO": 0.5},
    "Edge-Loc": {"ETCH": 3.0, "CVD": 1.0, "CMP": 0.5, "LITHO": 0.5},
    "Center": {"CVD": 3.0, "ETCH": 1.0, "LITHO": 0.8, "CMP": 0.5},
    "Donut": {"LITHO": 3.0, "ETCH": 1.0, "CVD": 0.8, "CMP": 0.5},
    "Scratch": {"CMP": 3.0, "ETCH": 0.6, "CVD": 0.6, "LITHO": 0.6},
    "Loc": {"CVD": 2.8, "ETCH": 1.5, "CMP": 0.6, "LITHO": 0.6},
}


class InvestigationState(TypedDict, total=False):
    case_id: str
    lot_id: str
    wafer_ids: list[str]
    detected_at_tool: str
    detected_ts: str
    vision_summary: dict[str, Any]
    dominant_signature: str
    is_novel: bool
    suspects: list[dict[str, Any]]
    cohort_results: list[dict[str, Any]]
    ranked_hypotheses: list[dict[str, Any]]
    rag_hits: list[dict[str, Any]]
    dossier: dict[str, Any]
    audit_hash: str
    loop_count: int
    trace: list[dict[str, Any]]
    time_to_triage_s: float


def observe_node(state: InvestigationState) -> InvestigationState:
    """OBSERVE: Run WaferNetHybrid vision analysis across lot wafers."""
    vis = analyze_wafer_vision_signature(
        wafer_ids=state["wafer_ids"], return_gradcam=True, case_id=state["case_id"]
    )
    results = vis["results"]
    defect_calls = [r["predicted_class"] for r in results if r["predicted_class"] != "none"]
    dom_sig = max(set(defect_calls), key=defect_calls.count) if defect_calls else "none"
    novel_count = sum(1 for r in results if r["novelty"]["is_novel"])
    is_novel = novel_count >= max(2, len(results) // 5)

    top_rep = next((r for r in results if r["predicted_class"] == dom_sig), results[0])
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "OBSERVE",
            "dominant_signature": dom_sig,
            "defect_wafers": len(defect_calls),
            "novel_wafers": novel_count,
            "gradcam_peak": top_rep["gradcam_peak"],
        }
    )
    return {
        **state,
        "vision_summary": top_rep,
        "dominant_signature": dom_sig,
        "is_novel": is_novel,
        "loop_count": 0,
        "trace": trace,
    }


def hypothesise_node(state: InvestigationState) -> InvestigationState:
    """HYPOTHESISE: Extract upstream process chambers from lot route, excluding INSP/METRO/TEST."""
    rt = get_runtime()
    lot_route = rt.routing_df[rt.routing_df["lot_id"].astype(str) == state["lot_id"]].sort_values("step_seq")
    sig = state["dominant_signature"]
    priors = SIGNATURE_MODULE_PRIOR.get(sig, {"ETCH": 1.0, "CVD": 1.0, "LITHO": 1.0, "CMP": 1.0})

    # Keep only upstream process modules (Downstream-Blame prevention)
    upstream = lot_route[~lot_route["module"].astype(str).isin(DOWNSTREAM_MODULES)].copy()
    # Deduplicate by chamber_id keeping the step with highest prior
    candidates: dict[str, dict[str, Any]] = {}
    for ch_id, mod, t_in in zip(
        upstream["chamber_id"].astype(str),
        upstream["module"].astype(str),
        upstream["track_in_ts"],
    ):
        prior = priors.get(mod, 0.5)
        if ch_id not in candidates or prior > candidates[ch_id]["prior"]:
            candidates[ch_id] = {
                "chamber_id": ch_id,
                "module": mod,
                "track_in_ts": t_in.isoformat(),
                "prior": prior,
            }

    suspects = sorted(candidates.values(), key=lambda x: x["prior"], reverse=True)[:5]
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "HYPOTHESISE",
            "excluded_detection_tool": state.get("detected_at_tool", "INSP-11"),
            "candidate_chambers": [s["chamber_id"] for s in suspects],
        }
    )
    return {**state, "suspects": suspects, "trace": trace}


async def verify_node(state: InvestigationState) -> InvestigationState:
    """VERIFY: Run concurrent cohort telemetry queries across all suspect chambers."""
    cohorts = await query_cohorts_concurrent(
        suspects=state["suspects"],
        signature=state["dominant_signature"],
        case_id=state["case_id"],
    )
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "VERIFY",
            "cohorts_checked": len(cohorts),
            "injection_flags": sum(1 for c in cohorts if c.get("injection_detected")),
        }
    )
    return {**state, "cohort_results": cohorts, "loop_count": state.get("loop_count", 0) + 1, "trace": trace}


def reevaluate_node(state: InvestigationState) -> InvestigationState:
    """RE-EVALUATE: Bayes-style posterior ranking combining signature prior + sensor drift + cohort lift."""
    sig = state["dominant_signature"]
    priors = SIGNATURE_MODULE_PRIOR.get(sig, {"ETCH": 1.0, "CVD": 1.0, "LITHO": 1.0, "CMP": 1.0})

    scored: list[dict[str, Any]] = []
    for c in state["cohort_results"]:
        prior = priors.get(str(c["module"]), 0.5)
        drift_z = float(c["max_drift_z"])
        lift = float(c["lift"])
        # Posterior score rewards matching physics prior AND strong numeric sensor drift / lift
        posterior = round(prior * (1.0 + 2.5 * drift_z + 0.6 * max(lift - 1.0, 0.0)), 3)
        scored.append({**c, "posterior_score": posterior})

    scored.sort(key=lambda x: x["posterior_score"], reverse=True)
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "RE-EVALUATE",
            "top_suspect": scored[0]["chamber_id"],
            "top_posterior": scored[0]["posterior_score"],
            "falsified": [x["chamber_id"] for x in scored[1:3]],
        }
    )
    return {**state, "ranked_hypotheses": scored, "trace": trace}


def draft_node(state: InvestigationState) -> InvestigationState:
    """RETRIEVE + DRAFT: Pull SOP/8D citations and draft gate-verified EightDDossier."""
    ranked = state["ranked_hypotheses"]
    winner = ranked[0]
    falsified = ranked[1:3] if len(ranked) >= 3 else ranked[1:2]

    query = f"{state['dominant_signature']} excursion on {winner['module']} sensor drift"
    rag_out = retrieve_fab_sop_and_8d_rag(
        query=query,
        module=str(winner["module"]),
        signature=state["dominant_signature"],
        k=4,
        case_id=state["case_id"],
    )

    dossier, audit_hash = draft_8d_containment_dossier(
        case_id=state["case_id"],
        lot_id=state["lot_id"],
        signature=state["dominant_signature"],
        root_cause_cohort=winner,
        falsified_cohorts=falsified,
        rag_hits=rag_out["hits"],
    )
    trace = list(state.get("trace", []))
    trace.append(
        {
            "step": "DRAFT",
            "citations": dossier.citations,
            "status": dossier.status,
            "audit_hash": audit_hash[:16],
        }
    )
    return {
        **state,
        "rag_hits": rag_out["hits"],
        "dossier": dossier.model_dump(),
        "audit_hash": audit_hash,
        "trace": trace,
    }


def build_investigation_graph() -> Any:
    """Compile the LangGraph investigation state machine."""
    graph = StateGraph(InvestigationState)
    graph.add_node("observe", observe_node)
    graph.add_node("hypothesise", hypothesise_node)
    graph.add_node("verify", verify_node)
    graph.add_node("reevaluate", reevaluate_node)
    graph.add_node("draft", draft_node)

    graph.set_entry_point("observe")
    graph.add_edge("observe", "hypothesise")
    graph.add_edge("hypothesise", "verify")
    graph.add_edge("verify", "reevaluate")
    graph.add_edge("reevaluate", "draft")
    graph.add_edge("draft", END)
    return graph.compile()


async def run_investigation(
    case_id: str, lot_id: str, wafer_ids: list[str], detected_at_tool: str = "INSP-11", detected_ts: str = ""
) -> InvestigationState:
    """Execute one full end-to-end investigation and record wall-clock triage time."""
    t0 = time.perf_counter()
    app = build_investigation_graph()
    result: InvestigationState = await app.ainvoke(
        {
            "case_id": case_id,
            "lot_id": lot_id,
            "wafer_ids": wafer_ids,
            "detected_at_tool": detected_at_tool,
            "detected_ts": detected_ts,
        }
    )
    result["time_to_triage_s"] = round(time.perf_counter() - t0, 3)
    return result