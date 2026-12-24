"""Cross-correlation tool clock-skew estimation (PRD Section 5.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_clock_skew(
    telemetry_df: pd.DataFrame,
    pm_df: pd.DataFrame,
    chamber_id: str,
    max_lag_s: int = 120,
    step_s: int = 30,
) -> float:
    """Estimate tool clock offset (seconds) by correlating pressure steps with PM end events."""
    ch_tel = telemetry_df[telemetry_df["chamber_id"].astype(str) == chamber_id].sort_values("ts")
    ch_pm = pm_df[pm_df["chamber_id"].astype(str) == chamber_id]
    if ch_tel.empty or ch_pm.empty:
        return 0.0

    # Pressure-change signal s(t) on 30-second grid around PM windows
    s_series = ch_tel.set_index("ts")["CHMBR_PRESS_mTorr"].ffill(limit=2).diff().fillna(0.0)
    pm_ends = pd.to_datetime(ch_pm["end_ts"])

    lags = np.arange(-max_lag_s, max_lag_s + 1, step_s, dtype=np.int64)
    best_lag = 0.0
    best_score = -1e18

    tel_ts_ns = s_series.index.astype("int64").to_numpy()
    tel_vals = s_series.to_numpy(dtype=np.float64)

    for lag in lags:
        shifted_pm_ns = (pm_ends + pd.Timedelta(seconds=int(lag))).astype("int64").to_numpy()
        idx = np.searchsorted(tel_ts_ns, shifted_pm_ns)
        idx = np.clip(idx, 0, len(tel_vals) - 1)
        score = float(np.sum(tel_vals[idx]))
        if score > best_score:
            best_score = score
            best_lag = float(lag)

    return best_lag