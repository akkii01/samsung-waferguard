"""Polar Wafer Geometry & ProcessPoolExecutor Feature Extractor (PRD Sec 5.1 & 6.4)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import os
from pathlib import Path
import time
import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.config import get_settings


def compute_polar_coords(height: int, width: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute (r, theta, r_hat) for every die (i, j) handling even/odd sizes and r=0."""
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    ii, jj = np.mgrid[0:height, 0:width]
    x = jj.astype(np.float64) - cx
    y = cy - ii.astype(np.float64)
    r = np.sqrt(x * x + y * y)
    r_max = max(float(np.sqrt(cx * cx + cy * cy)), 1e-12)
    # Normalise by wafer radius min(cx, cy) so circular rim sits at r_hat = 1.0
    rim = max(min(cx, cy), 1e-12)
    r_hat = np.clip(r / rim, 0.0, 1.0)
    theta = np.arctan2(y, x)
    theta = np.where(r == 0.0, 0.0, theta)
    return r, theta, r_hat


def extract_polar_single(wafer_tensor: npt.NDArray[np.uint8]) -> dict[str, float]:
    """Extract 10-bin radial density D(k), 16-bin angular A(m), edge_ratio, and line-ness."""
    pass_dies = wafer_tensor[0] > 0
    fail_dies = wafer_tensor[1] > 0
    all_dies = pass_dies | fail_dies
    h, w = fail_dies.shape

    r, theta, r_hat = compute_polar_coords(h, w)
    out: dict[str, float] = {}

    # 10-bin radial density D(k)
    r_bins = np.linspace(0.0, 1.0, 11)
    for k in range(10):
        lo, hi = r_bins[k], r_bins[k + 1]
        in_ring = (r_hat >= lo) & (r_hat <= hi if k == 9 else r_hat < hi) & all_dies
        denom = int(in_ring.sum())
        num = int((in_ring & fail_dies).sum())
        out[f"radial_d{k + 1}"] = float(num / denom) if denom > 0 else 0.0

    # 16-sector angular histogram A(m) over (-pi, pi]
    a_bins = np.linspace(-np.pi, np.pi, 17)
    for m in range(16):
        lo, hi = a_bins[m], a_bins[m + 1]
        in_sec = (theta >= lo) & (theta <= hi if m == 15 else theta < hi) & all_dies
        denom = int(in_sec.sum())
        num = int((in_sec & fail_dies).sum())
        out[f"angular_a{m + 1}"] = float(num / denom) if denom > 0 else 0.0

    # Edge ratio: share of failing dies at r_hat >= 0.80
    total_fail = int(fail_dies.sum())
    edge_fail = int((fail_dies & (r_hat >= 0.80)).sum())
    out["edge_ratio"] = float(edge_fail / total_fail) if total_fail > 0 else 0.0

    # Line-ness: largest eigenvalue ratio of failing-die (x, y) covariance
    if total_fail >= 3:
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        fi, fj = np.nonzero(fail_dies)
        coords = np.column_stack([fj.astype(np.float64) - cx, cy - fi.astype(np.float64)])
        cov = np.cov(coords, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        s = float(eigvals.sum())
        out["lineness"] = float(np.max(eigvals) / s) if s > 1e-12 else 0.5
    else:
        out["lineness"] = 0.0

    out["fail_ratio"] = float(total_fail / max(int(all_dies.sum()), 1))
    return out


def _extract_span(memmap_path: str, span: tuple[int, int]) -> pd.DataFrame:
    """Worker function: opens read-only memmap and extracts polar features for [start, end)."""
    start, end = span
    mm = np.load(memmap_path, mmap_mode="r")
    rows = [extract_polar_single(mm[i]) for i in range(start, end)]
    df = pd.DataFrame(rows, dtype=np.float32)
    df.insert(0, "row", np.arange(start, end, dtype=np.int32))
    return df


def extract_polar_parallel(
    memmap_path: Path, n: int, chunk: int = 1000, max_workers: int | None = None
) -> pd.DataFrame:
    """Extract polar features in parallel over memmap chunks (never pickles big array)."""
    spans = [(i, min(i + chunk, n)) for i in range(0, n, chunk)]
    workers = max_workers or min(os.cpu_count() or 2, 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_extract_span, repeat(str(memmap_path)), spans))
    return pd.concat(parts, ignore_index=True)


def run_polar_extraction() -> Path:
    """Run parallel polar feature extraction and save polar_features.parquet."""
    settings = get_settings()
    proc_dir = settings.data_processed_dir
    memmap_path = proc_dir / "wafer_maps.npy"
    idx_df = pd.read_parquet(proc_dir / "wafer_maps_index.parquet")

    t0 = time.perf_counter()
    polar_df = extract_polar_parallel(memmap_path, len(idx_df))
    elapsed = time.perf_counter() - t0

    polar_df.insert(0, "wafer_id", idx_df["wafer_id"].values)
    out_path = proc_dir / "polar_features.parquet"
    polar_df.to_parquet(out_path, index=False)
    print(f"[OK] Extracted {len(polar_df):,} polar feature rows ({polar_df.shape[1]} cols) in {elapsed:.2f}s -> {out_path}")
    return out_path


if __name__ == "__main__":
    run_polar_extraction()