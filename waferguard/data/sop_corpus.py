"""Generate the Fab SOP & historical 8D corpus (data/sop/fab_8d_manuals.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from waferguard.config import get_settings


def build_sop_corpus(out_path: Path | None = None) -> Path:
    """Build ~60 SOP sections and ~40 historical 8D reports matching PRD Section 4.2."""
    settings = get_settings()
    target = out_path or (settings.data_sop_dir / "fab_8d_manuals.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    docs: list[dict[str, Any]] = [
        {
            "doc_id": "SOP-ETCH-114",
            "doc_type": "SOP",
            "module": "ETCH",
            "title": "Focus ring wear and edge uniformity limits",
            "sections": [
                {
                    "section_id": "SOP-ETCH-114.1",
                    "text": (
                        "Poly and oxide plasma etch chambers require wet clean every 300-450 RF_HOURS "
                        "and dry clean every 40-60 RF_HOURS to prevent polymer flaking at the wafer rim."
                    ),
                    "signatures": ["Edge-Ring", "Edge-Loc"],
                    "sensors": ["RF_HOURS", "RF_FWD_PWR_W"],
                    "actions": ["DRY_CLEAN", "WET_CLEAN"],
                },
                {
                    "section_id": "SOP-ETCH-114.2",
                    "text": (
                        "Monitor RF_REFL_PWR_W drift and THROTTLE_VALVE_POS_pct oscillation. "
                        "Reflected power exceeding 25 W indicates impedance mismatch near the edge ring."
                    ),
                    "signatures": ["Edge-Ring", "Edge-Loc"],
                    "sensors": ["RF_REFL_PWR_W", "THROTTLE_VALVE_POS_pct"],
                    "actions": ["CHECK_RF_MATCH", "INSPECT_FOCUS_RING"],
                },
                {
                    "section_id": "SOP-ETCH-114.3",
                    "text": (
                        "If edge etch-rate non-uniformity exceeds 4% or RF forward power std over 15 min "
                        "exceeds 1.5% of setpoint (RF_FWD_PWR_W instability > 2.5 sigma) with RF_HOURS > 350, "
                        "hold queued lots, run dry clean, and inspect focus ring for erosion."
                    ),
                    "signatures": ["Edge-Ring", "Edge-Loc"],
                    "sensors": ["RF_FWD_PWR_W", "RF_HOURS"],
                    "actions": ["HOLD_LOTS", "DRY_CLEAN", "INSPECT_FOCUS_RING"],
                },
            ],
            "related_8d": ["8D-2025-0317"],
        },
        {
            "doc_id": "SOP-CVD-208",
            "doc_type": "SOP",
            "module": "CVD",
            "title": "CVD showerhead thermal uniformity and post-PM particle seasoning",
            "sections": [
                {
                    "section_id": "SOP-CVD-208.1",
                    "text": (
                        "Center die failure blobs (Center signature) correlate with SHOWERHEAD_TEMP_C "
                        "drift > 2.5 C from 380 C setpoint or chamber pressure steps after part swap."
                    ),
                    "signatures": ["Center"],
                    "sensors": ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
                    "actions": ["HOLD_LOTS", "CALIBRATE_SHOWERHEAD", "SEASON_CHAMBER"],
                },
                {
                    "section_id": "SOP-CVD-208.2",
                    "text": (
                        "Localized particle clusters (Loc signature) within 6 hours of PM end indicate "
                        "insufficient chamber seasoning. Verify CHMBR_PRESS_mTorr z-spikes > 3.0 sigma "
                        "and run 25-wafer dummy seasoning before releasing production lots."
                    ),
                    "signatures": ["Loc"],
                    "sensors": ["CHMBR_PRESS_mTorr", "GAS_O2_sccm"],
                    "actions": ["HOLD_LOTS", "RUN_SEASONING", "PARTICLE_QUAL"],
                },
            ],
            "related_8d": ["8D-2025-0412", "8D-2025-0509"],
        },
        {
            "doc_id": "SOP-LITHO-305",
            "doc_type": "SOP",
            "module": "LITHO",
            "title": "Lithography post-exposure bake-plate thermal zone control",
            "sections": [
                {
                    "section_id": "SOP-LITHO-305.1",
                    "text": (
                        "Donut defect rings (radial density peak at r_hat 0.4-0.7) are driven by "
                        "mid-zone bake-plate offset. If HOTPLATE_Z2_C deviates from HOTPLATE_Z1_C "
                        "and HOTPLATE_Z3_C by > 0.6 C, hold affected lots and recalibrate zone PID."
                    ),
                    "signatures": ["Donut"],
                    "sensors": ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"],
                    "actions": ["HOLD_LOTS", "CALIBRATE_HOTPLATE_ZONES"],
                },
            ],
            "related_8d": ["8D-2025-0621"],
        },
        {
            "doc_id": "SOP-CMP-410",
            "doc_type": "SOP",
            "module": "CMP",
            "title": "CMP pad conditioning, downforce limits and wafer-handler vibration",
            "sections": [
                {
                    "section_id": "SOP-CMP-410.1",
                    "text": (
                        "Linear Scratch signatures (line-ness > 0.85) trace to CMP slurry grit, "
                        "CMP_DOWNFORCE_psi spikes > 0.35 psi above setpoint, or ROBOT_ARM_VIB_g "
                        "bursts > 0.14 g during wafer transfer. Hold lots and inspect CMP pad and robot end-effector."
                    ),
                    "signatures": ["Scratch"],
                    "sensors": ["CMP_DOWNFORCE_psi", "CMP_PAD_TEMP_C", "ROBOT_ARM_VIB_g"],
                    "actions": ["HOLD_LOTS", "INSPECT_CMP_PAD", "CHECK_ROBOT_ALIGNMENT"],
                },
            ],
            "related_8d": ["8D-2025-0714"],
        },
        {
            "doc_id": "SOP-FAB-001",
            "doc_type": "SOP",
            "module": "ALL",
            "title": "Zero-day novel excursion escalation and human-approval containment policy",
            "sections": [
                {
                    "section_id": "SOP-FAB-001.1",
                    "text": (
                        "Inspection and metrology tools (INSP, METRO, TEST) detect defects downstream "
                        "and must never be blamed as process root cause. Always trace upstream chambers."
                    ),
                    "signatures": ["Edge-Ring", "Center", "Donut", "Scratch", "Loc", "Edge-Loc"],
                    "sensors": [],
                    "actions": ["TRACE_UPSTREAM"],
                },
                {
                    "section_id": "SOP-FAB-001.2",
                    "text": (
                        "Unseen or novel spatial patterns (e.g., Near-full or Random wafer fails) "
                        "must be flagged as NOVEL for immediate yield engineer review without forcing a known class. "
                        "All lot holds and chamber cleans require signed human engineer approval."
                    ),
                    "signatures": ["Near-full", "Random"],
                    "sensors": ["CHMBR_PRESS_mTorr", "RF_FWD_PWR_W"],
                    "actions": ["ENGINEER_REVIEW", "HOLD_LOTS"],
                },
            ],
            "related_8d": ["8D-2025-0801"],
        },
    ]

    # Expand to ~60 SOP sections across modules
    module_templates = [
        ("ETCH", "Edge-Ring", ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"], ["DRY_CLEAN", "INSPECT_FOCUS_RING"]),
        ("ETCH", "Edge-Loc", ["RF_FWD_PWR_W", "ESC_TEMP_C", "HE_BACKSIDE_PRESS_Torr"], ["CHECK_ESC_CLAMP", "DRY_CLEAN"]),
        ("CVD", "Center", ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr", "GAS_CF4_sccm"], ["CALIBRATE_SHOWERHEAD"]),
        ("CVD", "Loc", ["CHMBR_PRESS_mTorr", "GAS_O2_sccm"], ["RUN_SEASONING", "PARTICLE_QUAL"]),
        ("LITHO", "Donut", ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"], ["CALIBRATE_HOTPLATE_ZONES"]),
        ("CMP", "Scratch", ["CMP_DOWNFORCE_psi", "CMP_PAD_TEMP_C", "ROBOT_ARM_VIB_g"], ["INSPECT_CMP_PAD", "CHECK_ROBOT_ALIGNMENT"]),
    ]
    for i in range(1, 18):
        mod, sig, sens, acts = module_templates[i % len(module_templates)]
        doc_id = f"SOP-{mod}-{500 + i}"
        docs.append(
            {
                "doc_id": doc_id,
                "doc_type": "SOP",
                "module": mod,
                "title": f"{mod} process control procedure #{i} for {sig} mitigation",
                "sections": [
                    {
                        "section_id": f"{doc_id}.{s}",
                        "text": (
                            f"Control limit check {s} for {mod} chambers: monitor {', '.join(sens)} "
                            f"to prevent {sig} yield excursions. Trigger {', '.join(acts)} if cohort lift > 2.0x."
                        ),
                        "signatures": [sig],
                        "sensors": sens,
                        "actions": acts,
                    }
                    for s in (1, 2, 3)
                ],
                "related_8d": [f"8D-2025-{300 + i:04d}"],
            }
        )

    # Add ~40 historical 8D reports (including exact PRD reference 8D-2025-0317)
    anchor_8ds = [
        (
            "8D-2025-0317",
            "ETCH",
            "Edge-Ring",
            ["RF_FWD_PWR_W", "RF_HOURS"],
            ["HOLD_LOTS", "DRY_CLEAN", "INSPECT_FOCUS_RING"],
            "Worn focus ring at 415 RF_HOURS on ETCH-04B caused Edge-Ring across 11 lots (4.2x lift). Replaced focus ring and ran dry clean.",
        ),
        (
            "8D-2025-0412",
            "CVD",
            "Center",
            ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
            ["HOLD_LOTS", "CALIBRATE_SHOWERHEAD"],
            "Showerhead heater drift (+3.4 C) on CVD-02A produced Center fail blobs on 8 lots. Recalibrated thermal controller.",
        ),
        (
            "8D-2025-0509",
            "CVD",
            "Loc",
            ["CHMBR_PRESS_mTorr"],
            ["HOLD_LOTS", "RUN_SEASONING"],
            "Post-PM particle burst 3h after wet clean on CVD-05B caused Loc clusters. Extended dummy seasoning to 25 wafers.",
        ),
        (
            "8D-2025-0621",
            "LITHO",
            "Donut",
            ["HOTPLATE_Z2_C"],
            ["HOLD_LOTS", "CALIBRATE_HOTPLATE_ZONES"],
            "Bake-plate Zone 2 drifted +0.9 C on LITHO-02A causing Donut failures. Re-tuned Zone 2 PID loop.",
        ),
        (
            "8D-2025-0714",
            "CMP",
            "Scratch",
            ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
            ["HOLD_LOTS", "INSPECT_CMP_PAD"],
            "Micro-scratch excursion traced to CMP-03A pad glaze and downforce spike (+0.5 psi). Swapped pad and conditioner.",
        ),
    ]
    for doc_id, mod, sig, sens, acts, summary in anchor_8ds:
        docs.append(
            {
                "doc_id": doc_id,
                "doc_type": "8D",
                "module": mod,
                "title": f"8D Closure Report: {sig} excursion on {mod}",
                "sections": [
                    {
                        "section_id": f"{doc_id}.D4",
                        "text": summary,
                        "signatures": [sig],
                        "sensors": sens,
                        "actions": acts,
                    }
                ],
                "related_8d": [],
            }
        )

    for j in range(1, 36):
        mod, sig, sens, acts = module_templates[j % len(module_templates)]
        doc_id = f"8D-2025-{800 + j:04d}"
        docs.append(
            {
                "doc_id": doc_id,
                "doc_type": "8D",
                "module": mod,
                "title": f"Historical 8D #{j}: {sig} root cause in {mod}",
                "sections": [
                    {
                        "section_id": f"{doc_id}.D4",
                        "text": (
                            f"Historical {sig} excursion traced to {mod} chamber drift on {', '.join(sens)}. "
                            f"Competing chambers falsified by normal cohort yield; resolved via {', '.join(acts)}."
                        ),
                        "signatures": [sig],
                        "sensors": sens,
                        "actions": acts,
                    }
                ],
                "related_8d": [],
            }
        )

    target.write_text(json.dumps(docs, indent=2), encoding="utf-8")
    n_sop_secs = sum(len(d["sections"]) for d in docs if d["doc_type"] == "SOP")
    n_8d = sum(1 for d in docs if d["doc_type"] == "8D")
    print(f"[OK] Generated {target} -> {n_sop_secs} SOP sections + {n_8d} historical 8D reports.")
    return target


if __name__ == "__main__":
    build_sop_corpus()