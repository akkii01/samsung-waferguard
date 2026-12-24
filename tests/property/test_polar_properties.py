"""Hypothesis property-based tests for Polar Wafer Geometry (PRD Sec 5.1 & 6.7)."""

from __future__ import annotations

from hypothesis import given, strategies as st
import numpy as np

from waferguard.features.polar import compute_polar_coords, extract_polar_single


@given(
    h=st.integers(min_value=8, max_value=64),
    w=st.integers(min_value=8, max_value=64),
)
def test_polar_coordinate_invariants(h: int, w: int) -> None:
    """r >= 0, r_hat in [0, 1], theta in [-pi, pi], and no NaNs for any even/odd grid."""
    r, theta, r_hat = compute_polar_coords(h, w)
    assert r.shape == (h, w)
    assert np.all(r >= 0.0)
    assert np.all((r_hat >= 0.0) & (r_hat <= 1.0))
    assert np.all((theta >= -np.pi) & (theta <= np.pi))
    assert np.isfinite(r).all() and np.isfinite(theta).all()


def test_empty_wafer_produces_zero_histograms() -> None:
    """PRD Sec 5.1 edge case: empty wafer -> all-zero histograms, zero division safe."""
    empty = np.zeros((3, 64, 64), dtype=np.uint8)
    feats = extract_polar_single(empty)
    assert all(v == 0.0 for v in feats.values())