"""Vectorised Pandas telemetry alignment (merge_asof), drift features & 48-D wafer summary."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from waferguard.config import get_settings
from waferguard.features.skew import estimate_clock_skew

CORE_SENSORS: list[str] = [
    "RF_FWD_PWR_W",
    "RF_REFL_PWR_W",
    "CHMBR_PRESS_mTorr",
    "THROTTLE_VALVE_POS_pct",
    "ESC_TEMP_C",
    "HE_BACKSIDE_PRESS_Torr",
    "GAS_CF4_sccm",
    "GAS_O2_sccm",
    "SHOWERHEAD_TEMP_C",
    "HOTPLATE_Z1_C",
    "HOTPLATE_Z2_C",
    "HOTPLATE_Z3_C",
    "CMP_DOWNFORCE_psi",
    "CMP_PAD_TEMP_C",
    "ROBOT_ARM_VIB_g",
    "RF_HOURS",
]


def run_telemetry_pipeline() -> Path:
    """Estimate clock skew, align telemetry via merge_asof, compute drift & 48-D summary."""
    settings = get_settings()
    proc_dir = settings.data_processed_dir

    idx_df = pd.read_parquet(proc_dir / "wafer_maps_index.parquet")
    routing_df = pd.read_parquet(proc_dir / "tool_routing_steps.parquet")
    tel_df = pd.read_parquet(proc_dir / "chamber_telemetry.parquet")
    pm_df = pd.read_parquet(proc_dir / "pm_maintenance_logs.parquet")

    # 1. Estimate per-chamber clock skew and correct timestamps
    chambers = sorted(tel_df["chamber_id"].astype(str).unique().tolist())
    est_skews = {c: estimate_clock_skew(tel_df, pm_df, c) for c in chambers}
    (proc_dir / "estimated_clock_skews.json").write_text(
        json.dumps(est_skews, indent=2), encoding="utf-8"
    )

    tel_df = tel_df.copy()
    tel_skew_td = pd.to_timedelta(tel_df["chamber_id"].astype(str).map(est_skews).fillna(0.0), unit="s")
    tel_df["ts_aligned"] = tel_df["ts"] - tel_skew_td

    # 2. Forward-fill <= 1 step (no zero-fill) + missing flags
    tel_df = tel_df.sort_values(["chamber_id", "ts_aligned"]).reset_index(drop=True)
    for col in CORE_SENSORS:
        tel_df[col] = tel_df.groupby("chamber_id", observed=True)[col].ffill(limit=1)

    # 3. Vectorised drift features (rolling 15-min RF stability & pressure z-score)
    grp = tel_df.groupby("chamber_id", observed=True)
    rf_std = grp["RF_FWD_PWR_W"].transform(lambda s: s.rolling(3, min_periods=1).std().fillna(0.0))
    rf_mean = grp["RF_FWD_PWR_W"].transform(lambda s: s.rolling(3, min_periods=1).mean().fillna(1200.0))
    tel_df["rf_stability_15m"] = (rf_std / (rf_mean.abs() + 1e-6)).astype(np.float32)

    p_mean = grp["CHMBR_PRESS_mTorr"].transform("mean")
    p_std = grp["CHMBR_PRESS_mTorr"].transform("std").replace(0.0, 1.0)
    tel_df["pressure_z"] = ((tel_df["CHMBR_PRESS_mTorr"] - p_mean) / p_std).astype(np.float32)

    # 4. Align routing steps to chamber telemetry with pd.merge_asof(by='chamber_id', tolerance='10min')
    proc_routes = routing_df[~routing_df["module"].astype(str).isin({"INSP", "TEST"})].copy()
    r_skew_td = pd.to_timedelta(proc_routes["chamber_id"].astype(str).map(est_skews).fillna(0.0), unit="s")
    proc_routes["ts_aligned"] = proc_routes["track_in_ts"] - r_skew_td

    # merge_asof requires global monotonic sort on key
    proc_routes["chamber_key"] = proc_routes["chamber_id"].astype(str)
    tel_df["chamber_key"] = tel_df["chamber_id"].astype(str)
    proc_routes = proc_routes.sort_values("ts_aligned").reset_index(drop=True)
    tel_sorted = tel_df.sort_values("ts_aligned").reset_index(drop=True)

    aligned_steps = pd.merge_asof(
        proc_routes,
        tel_sorted[["chamber_key", "ts_aligned", "rf_stability_15m", "pressure_z"] + CORE_SENSORS],
        on="ts_aligned",
        by="chamber_key",
        tolerance=pd.Timedelta("10min"),
        direction="nearest",
    )
    unmatched = int(aligned_steps["RF_FWD_PWR_W"].isna().sum())
    print(f"[OK] merge_asof aligned {len(aligned_steps):,} process steps (unmatched outside tolerance: {unmatched})")

    # 5. Aggregate per-lot 48-D sensor summary (16 sensors x [mean, std, max] = 48 features)
    lot_summary = aligned_steps.groupby("lot_id", observed=True)[CORE_SENSORS].agg(["mean", "std", "max"])
    lot_summary.columns = [f"{c}_{stat}" for c, stat in lot_summary.columns]
    lot_summary = lot_summary.fillna(0.0).astype(np.float32).reset_index()

    # Broadcast lot-level 48-D sensor summary to every wafer
    wafer_summary = idx_df[["wafer_id", "lot_id", "row"]].merge(lot_summary, on="lot_id", how="left")
    sensor_cols = [c for c in wafer_summary.columns if c not in {"wafer_id", "lot_id", "row"}]
    wafer_summary[sensor_cols] = wafer_summary[sensor_cols].fillna(0.0).astype(np.float32)

    out_path = proc_dir / "wafer_sensor_summary.parquet"
    wafer_summary.to_parquet(out_path, index=False)
    print(f"[OK] Saved {len(wafer_summary):,} wafer sensor summaries ({len(sensor_cols)}-D) -> {out_path}")
    return out_path


if __name__ == "__main__":
    run_telemetry_pipeline()