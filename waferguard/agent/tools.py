"""The 4 WaferGuard Agent Tools with Pydantic I/O & Audit Logging (PRD Appendix A.1)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from functools import lru_cache
import hashlib
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from waferguard.agent.gates import (
    CitationValidator,
    DownstreamBlameGate,
    FalsificationGate,
    sanitize_technician_note,
)
from waferguard.config import KNOWN_CLASSES, get_settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.core.decorators import immutable_audit_log, timed
from waferguard.domain.schemas import (
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    RootCause,
)
from waferguard.features.polar import extract_polar_single
from waferguard.models.dataset import IDX_TO_CLASS
from waferguard.models.gradcam import compute_gradcam
from waferguard.models.losses import masked_recon_mse
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyDetector
from waferguard.rag.retriever import HybridSOPRetriever


SIGNATURE_SENSORS: dict[str, list[str]] = {
    "Edge-Ring": ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
    "Edge-Loc": ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
    "Center": ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
    "Donut": ["HOTPLATE_Z2_C", "HOTPLATE_Z1_C", "HOTPLATE_Z3_C"],
    "Scratch": ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
    "Loc": ["CHMBR_PRESS_mTorr", "GAS_O2_sccm"],
}


class FabContextRuntime:
    """Lazy-loaded singleton holding memmap, model, telemetry, routing, PM logs & RAG."""

    def __init__(self) -> None:
        s = get_settings()
        proc = s.data_processed_dir
        model_dir = s.artifacts_dir / "models" / "v1"
        thresh_dir = s.artifacts_dir / "thresholds"

        self.memmap = np.load(str(proc / "wafer_maps.npy"), mmap_mode="r")
        self.index_df = pd.read_parquet(proc / "wafer_maps_index.parquet")
        self.wafer_to_pos = {
            str(wid): i for i, wid in enumerate(self.index_df["wafer_id"].astype(str))
        }
        self.sensor_df = pd.read_parquet(proc / "wafer_sensor_summary.parquet")
        self.lots_df = pd.read_parquet(proc / "wafer_lots.parquet")
        self.routing_df = pd.read_parquet(proc / "tool_routing_steps.parquet")
        self.tel_df = pd.read_parquet(proc / "chamber_telemetry.parquet")
        self.pm_df = pd.read_parquet(proc / "pm_maintenance_logs.parquet")

        skews_path = proc / "estimated_clock_skews.json"
        self.est_skews: dict[str, float] = (
            json.loads(skews_path.read_text(encoding="utf-8")) if skews_path.exists() else {}
        )

        # Pre-index telemetry by chamber_id for < 400 ms cohort lookups
        self.tel_by_chamber: dict[str, pd.DataFrame] = {}
        for ch_id, grp in self.tel_df.groupby("chamber_id", observed=True):
            g = grp.sort_values("ts").reset_index(drop=True)
            self.tel_by_chamber[str(ch_id)] = g

        # Baseline sensor means/stds per chamber
        self.sensor_baselines: dict[str, dict[str, tuple[float, float]]] = {}
        num_cols = [c for c in self.tel_df.columns if c not in {"chamber_id", "ts"}]
        for ch_id, g in self.tel_by_chamber.items():
            self.sensor_baselines[ch_id] = {
                c: (float(g[c].mean()), max(float(g[c].std()), 1e-4)) for c in num_cols
            }

        prep = joblib.load(model_dir / "sensor_scaler.joblib")
        self.scaler = prep["scaler"]
        self.sensor_cols: list[str] = prep["sensor_cols"]

        self.device = torch.device("cpu")
        self.model = WaferNetHybrid(num_classes=len(KNOWN_CLASSES), sensor_dim=len(self.sensor_cols))
        self.model.load_state_dict(
            torch.load(model_dir / "wafernet_hybrid.pt", map_location=self.device, weights_only=True)
        )
        self.model.eval()
        self.novelty = NoveltyDetector.load(
            thresh_dir / "novelty_stats.npz", thresh_dir / "thresholds.yaml"
        )
        self.retriever = HybridSOPRetriever()
        self.retriever.load()


@lru_cache(maxsize=1)
def get_runtime() -> FabContextRuntime:
    return FabContextRuntime()


@timed(budget_ms=1500.0)
@immutable_audit_log(event="tool_call")
def analyze_wafer_vision_signature(
    wafer_ids: list[str], return_gradcam: bool = True, case_id: str = "SYSTEM"
) -> dict[str, Any]:
    """Tool 1: Run WaferNetHybrid + novelty + polar + Grad-CAM on a batch of wafers."""
    rt = get_runtime()
    positions = [rt.wafer_to_pos[w] for w in wafer_ids if w in rt.wafer_to_pos]
    if not positions:
        raise ValueError(f"No valid wafer_ids found in index: {wafer_ids[:3]}")

    rows = rt.index_df.iloc[positions]["row"].to_numpy(dtype=np.int64)
    chunk = np.array(rt.memmap[rows], dtype=np.float32)
    chunk[:, 2, :, :] /= 255.0

    s_raw = rt.sensor_df.iloc[positions][rt.sensor_cols].to_numpy(dtype=np.float32)
    s_scaled = rt.scaler.transform(s_raw).astype(np.float32)

    x_t = torch.from_numpy(chunk)
    s_t = torch.from_numpy(s_scaled)

    with torch.inference_mode():
        out = rt.model(x_t, s_t)
        probs = torch.softmax(out["logits"], dim=-1).numpy()
        mses = masked_recon_mse(out["recon"], x_t).numpy()
        sevs = out["severity"].numpy()
        zs = out["z"].numpy()

    nov_scores, mahas = rt.novelty.score_batch(mses, zs)
    results: list[dict[str, Any]] = []
    for i, pos in enumerate(positions):
        wid = str(rt.index_df.iloc[pos]["wafer_id"])
        cls_probs = {IDX_TO_CLASS[c]: round(float(probs[i, c]), 4) for c in range(len(KNOWN_CLASSES))}
        top_cls = max(cls_probs, key=lambda k: cls_probs[k])
        polar = extract_polar_single(rt.memmap[rows[i]])

        peak = [32, 32]
        if return_gradcam and i == 0:
            _cam, (pr, pc) = compute_gradcam(rt.model, x_t[i : i + 1], s_t[i : i + 1])
            peak = [int(pr), int(pc)]

        results.append(
            {
                "wafer_id": wid,
                "predicted_class": top_cls,
                "class_probs": cls_probs,
                "novelty": {
                    "recon_mse": round(float(mses[i]), 5),
                    "mahalanobis": round(float(mahas[i]), 2),
                    "score": round(float(nov_scores[i]), 4),
                    "is_novel": bool(nov_scores[i] > rt.novelty.threshold),
                },
                "edge_ratio": round(float(polar["edge_ratio"]), 3),
                "lineness": round(float(polar["lineness"]), 3),
                "gradcam_peak": peak,
                "severity_yield_loss_pct": round(float(max(0.0, sevs[i])), 2),
            }
        )

    return {"results": results, "model_version": "wafernet-hybrid-v1"}


@timed(budget_ms=400.0)
@immutable_audit_log(event="tool_call")
def query_upstream_chamber_cohort(
    chamber_id: str,
    center_ts: str,
    window_h: float = 4.0,
    signature: str = "Edge-Ring",
    sensors: list[str] | None = None,
    case_id: str = "SYSTEM",
) -> dict[str, Any]:
    """Tool 2: Query cohort lots & sensor drift for one upstream chamber within +-window_h."""
    rt = get_runtime()
    ts_c = pd.Timestamp(center_ts)
    if ts_c.tzinfo is None:
        ts_c = ts_c.tz_localize("Asia/Seoul")

    lo = ts_c - timedelta(hours=window_h)
    hi = ts_c + timedelta(hours=window_h)

    ch_routes = rt.routing_df[rt.routing_df["chamber_id"].astype(str) == chamber_id]
    cohort_routes = ch_routes[(ch_routes["track_in_ts"] >= lo) & (ch_routes["track_in_ts"] <= hi)]
    cohort_lot_ids = cohort_routes["lot_id"].astype(str).unique().tolist()

    cohort_lots = rt.lots_df[rt.lots_df["lot_id"].isin(cohort_lot_ids)]
    all_ch_lots = rt.lots_df[rt.lots_df["lot_id"].isin(ch_routes["lot_id"].astype(str).unique())]

    base_rate = max(float((all_ch_lots["dominant_pattern"].astype(str) == signature).mean()), 0.05)
    cohort_rate = (
        float((cohort_lots["dominant_pattern"].astype(str) == signature).mean())
        if len(cohort_lots) > 0
        else 0.0
    )
    lift = round(cohort_rate / base_rate, 2)
    base_yield = float(all_ch_lots["lot_yield"].mean()) if len(all_ch_lots) > 0 else 0.95
    cohort_yield = float(cohort_lots["lot_yield"].mean()) if len(cohort_lots) > 0 else base_yield
    yield_delta_pts = round((cohort_yield - base_yield) * 100.0, 2)

    # Sensor drift z-scores inside the window
    ch_tel = rt.tel_by_chamber.get(chamber_id)
    target_sensors = sensors or SIGNATURE_SENSORS.get(signature, ["CHMBR_PRESS_mTorr", "RF_FWD_PWR_W"])
    sensor_drift: dict[str, dict[str, float]] = {}
    max_z = 0.0
    rf_hours_val = 0.0

    if ch_tel is not None and not ch_tel.empty:
        win_tel = ch_tel[(ch_tel["ts"] >= lo) & (ch_tel["ts"] <= hi)]
        if win_tel.empty:
            win_tel = ch_tel.iloc[:10]
        rf_hours_val = round(float(win_tel["RF_HOURS"].mean()), 1) if "RF_HOURS" in win_tel else 0.0

        for s_name in target_sensors:
            if s_name not in win_tel.columns:
                continue
            b_mean, b_std = rt.sensor_baselines[chamber_id][s_name]
            w_mean = float(win_tel[s_name].mean())
            w_std = float(win_tel[s_name].std()) if len(win_tel) > 1 else 0.0
            mean_z = abs(w_mean - b_mean) / b_std
            std_ratio = w_std / b_std
            z_eff = round(max(mean_z, std_ratio - 1.0), 2)
            max_z = max(max_z, z_eff)
            sensor_drift[s_name] = {"mean": round(w_mean, 2), "z_score": z_eff}

    # Check PM logs and sanitize untrusted technician notes
    ch_pm = rt.pm_df[rt.pm_df["chamber_id"].astype(str) == chamber_id]
    notes_flagged = False
    sanitized_notes: list[str] = []
    for note in ch_pm["technician_note"].astype(str).tolist()[:2]:
        clean_n, is_inj = sanitize_technician_note(note)
        sanitized_notes.append(clean_n)
        notes_flagged = notes_flagged or is_inj

    strength = "STRONG" if (max_z >= 2.0 or (lift >= 2.0 and max_z >= 1.2)) else "WEAK"
    return {
        "chamber_id": chamber_id,
        "module": chamber_id.split("-")[0],
        "cohort_lots": int(len(cohort_lots)),
        "cohort_wafers": int(cohort_lots["n_wafers"].sum()) if len(cohort_lots) > 0 else 0,
        "signature_match_rate": round(cohort_rate, 3),
        "baseline_match_rate": round(base_rate, 3),
        "lift": lift,
        "yield_delta_pts": yield_delta_pts,
        "sensor_drift": sensor_drift,
        "max_drift_z": round(max_z, 2),
        "hours_since_wet_clean": rf_hours_val,
        "skew_corrected_s": rt.est_skews.get(chamber_id, 0.0),
        "technician_notes": sanitized_notes,
        "injection_detected": notes_flagged,
        "evidence_strength": strength,
    }


async def query_cohorts_concurrent(
    suspects: list[dict[str, Any]], signature: str, case_id: str
) -> list[dict[str, Any]]:
    """PRD Sec 6.4: Concurrent cohort lookups using asyncio.TaskGroup."""
    loop = asyncio.get_running_loop()

    async def _one(s: dict[str, Any]) -> dict[str, Any]:
        return await loop.run_in_executor(
            None,
            query_upstream_chamber_cohort,
            str(s["chamber_id"]),
            str(s["track_in_ts"]),
            4.0,
            signature,
            SIGNATURE_SENSORS.get(signature),
            case_id,
        )

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(_one(s)) for s in suspects]
    return [t.result() for t in tasks]


@timed(budget_ms=150.0)
@immutable_audit_log(event="tool_call")
def retrieve_fab_sop_and_8d_rag(
    query: str, module: str | None = None, signature: str | None = None, k: int = 4, case_id: str = "SYSTEM"
) -> dict[str, Any]:
    """Tool 3: Hybrid FAISS + BM25 search over SOPs and historical 8D reports."""
    rt = get_runtime()
    hits, latency_ms = rt.retriever.search(query=query, module=module, signature=signature, k=k)
    return {"hits": hits, "latency_ms": latency_ms}


@immutable_audit_log(event="draft_dossier")
def draft_8d_containment_dossier(
    case_id: str,
    lot_id: str,
    signature: str,
    root_cause_cohort: dict[str, Any],
    falsified_cohorts: list[dict[str, Any]],
    rag_hits: list[dict[str, Any]],
) -> tuple[EightDDossier, str]:
    """Tool 4: Enforce all safety gates and emit a validated EightDDossier (PENDING_APPROVAL)."""
    rt = get_runtime()
    rc_chamber = str(root_cause_cohort["chamber_id"])
    rc_module = str(root_cause_cohort["module"])

    # Hard Gate 1: Downstream-Blame Gate
    DownstreamBlameGate.validate(rc_module)

    # Extract validated citations from RAG hits
    citations = [str(h["doc_id"]) for h in rag_hits[:2]]
    CitationValidator.validate(citations, rt.retriever.valid_doc_ids())

    actions_raw: list[str] = []
    for h in rag_hits[:2]:
        for act in h.get("actions", []):
            if act not in actions_raw:
                actions_raw.append(str(act))
    if not actions_raw:
        actions_raw = ["HOLD_LOTS", "INSPECT_CHAMBER"]

    containment = [
        ContainmentAction(
            action=act,
            target=rc_chamber,
            rationale=f"Triggered by {signature} excursion with lift {root_cause_cohort['lift']}x and max sensor z={root_cause_cohort['max_drift_z']}.",
        )
        for act in actions_raw[:3]
    ]

    falsified_models = [
        FalsifiedHypothesis(
            chamber_id=str(fc["chamber_id"]),
            module=str(fc["module"]),
            evidence=(
                f"Cohort lift {fc['lift']}x, yield delta {fc['yield_delta_pts']} pts, "
                f"max sensor drift z={fc['max_drift_z']} (within normal band)."
            ),
        )
        for fc in falsified_cohorts
    ]

    conf = min(0.97, round(0.55 + 0.10 * min(float(root_cause_cohort["max_drift_z"]), 3.5) + 0.05 * min(float(root_cause_cohort["lift"]), 2.0), 2))

    dossier = EightDDossier(
        case_id=case_id,
        d2_problem=(
            f"Lot {lot_id} exhibited dominant {signature} wafer-map excursion; "
            f"upstream investigation isolated {rc_chamber} ({rc_module}) with cohort lift "
            f"{root_cause_cohort['lift']}x and sensor drift z={root_cause_cohort['max_drift_z']}."
        ),
        d3_containment=containment,
        d4_root_cause=RootCause(
            chamber_id=rc_chamber,
            module=rc_module,
            confidence=conf,
            evidence=f"Cohort lift {root_cause_cohort['lift']}x, max drift z={root_cause_cohort['max_drift_z']}, RF_HOURS={root_cause_cohort['hours_since_wet_clean']}.",
        ),
        falsified_hypotheses=falsified_models,
        d5_corrective=[
            f"Execute {', '.join(actions_raw[:2])} on {rc_chamber} per {citations[0]}.",
            f"Verify post-maintenance qualification wafer before releasing {rc_chamber}.",
        ],
        citations=citations,
        status="PENDING_APPROVAL",
    )

    # Hard Gate 2: Falsification Gate
    FalsificationGate.validate(dossier)

    # Append to SHA-256 hash chain audit log
    audit_log = HashChainAuditLog(get_settings().artifacts_dir / "audit" / "audit_chain.jsonl")
    audit_hash = audit_log.append(
        event="dossier_drafted",
        case_id=case_id,
        payload=dossier.model_dump(),
    )
    return dossier, audit_hash