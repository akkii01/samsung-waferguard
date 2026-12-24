"""Autoencoder MSE + Mahalanobis latent novelty detection with BH-FDR (PRD Section 5.4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml


@dataclass(slots=True, frozen=True)
class NoveltyVerdict:
    recon_mse: float
    mahalanobis: float
    score: float
    is_novel: bool


class NoveltyDetector:
    """Combines masked reconstruction MSE and shrinkage Mahalanobis distance on z [256]."""

    def __init__(
        self,
        mu_z: npt.NDArray[np.float64],
        inv_cov_z: npt.NDArray[np.float64],
        val_mse_sorted: npt.NDArray[np.float64],
        val_maha_sorted: npt.NDArray[np.float64],
        threshold: float,
        mu_mse: float,
        sigma_mse: float,
    ) -> None:
        self.mu_z = mu_z
        self.inv_cov_z = inv_cov_z
        self.val_mse_sorted = val_mse_sorted
        self.val_maha_sorted = val_maha_sorted
        self.threshold = float(threshold)
        self.mu_mse = float(mu_mse)
        self.sigma_mse = float(sigma_mse)

    @classmethod
    def fit(
        cls,
        val_mse: npt.NDArray[np.float64],
        val_z: npt.NDArray[np.float64],
        shrinkage: float = 1e-3,
        percentile: float = 98.5,
    ) -> NoveltyDetector:
        """Fit mean, shrunk inverse covariance, and empirical threshold on validation known wafers."""
        mu_z = val_z.mean(axis=0)
        centered = val_z - mu_z
        cov = np.cov(centered, rowvar=False) + shrinkage * np.eye(val_z.shape[1], dtype=np.float64)
        inv_cov_z = np.linalg.inv(cov)

        val_maha = np.einsum("ij,jk,ik->i", centered, inv_cov_z, centered)
        val_mse_sorted = np.sort(val_mse.astype(np.float64))
        val_maha_sorted = np.sort(val_maha.astype(np.float64))

        # Rank-normalised combined score on validation set
        mse_rank = np.searchsorted(val_mse_sorted, val_mse, side="right") / max(len(val_mse_sorted), 1)
        maha_rank = np.searchsorted(val_maha_sorted, val_maha, side="right") / max(len(val_maha_sorted), 1)
        combined = 0.5 * (mse_rank + maha_rank)
        threshold = float(np.percentile(combined, percentile))

        return cls(
            mu_z=mu_z,
            inv_cov_z=inv_cov_z,
            val_mse_sorted=val_mse_sorted,
            val_maha_sorted=val_maha_sorted,
            threshold=threshold,
            mu_mse=float(val_mse.mean()),
            sigma_mse=float(val_mse.std()),
        )

    def mahalanobis_sq(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        diff = z - self.mu_z
        return np.einsum("ij,jk,ik->i", diff, self.inv_cov_z, diff)

    def score_batch(
        self, mse: npt.NDArray[np.float64], z: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return (combined_score, mahalanobis_sq) for a batch of wafers."""
        maha = self.mahalanobis_sq(z.astype(np.float64))
        mse_r = np.searchsorted(self.val_mse_sorted, mse, side="right") / max(len(self.val_mse_sorted), 1)
        maha_r = np.searchsorted(self.val_maha_sorted, maha, side="right") / max(len(self.val_maha_sorted), 1)
        return 0.5 * (mse_r + maha_r), maha

    def verdict(self, mse_val: float, z_vec: npt.NDArray[np.float64]) -> NoveltyVerdict:
        scores, maha = self.score_batch(np.array([mse_val]), z_vec.reshape(1, -1))
        sc = float(scores[0])
        return NoveltyVerdict(
            recon_mse=round(float(mse_val), 6),
            mahalanobis=round(float(maha[0]), 3),
            score=round(sc, 4),
            is_novel=bool(sc > self.threshold),
        )

    def bh_fdr_flags(self, scores: npt.NDArray[np.float64], q: float = 0.05) -> npt.NDArray[np.bool_]:
        """Benjamini-Hochberg FDR control across wafers in a lot using empirical p-values."""
        pvals = np.clip(1.0 - scores, 1e-6, 1.0)
        m = len(pvals)
        order = np.argsort(pvals)
        sorted_p = pvals[order]
        thresholds = (np.arange(1, m + 1) / m) * q
        passed = np.where(sorted_p <= thresholds)[0]
        flags = np.zeros(m, dtype=bool)
        if len(passed) > 0:
            cutoff = int(passed[-1])
            flags[order[: cutoff + 1]] = True
        return flags

    def save(self, npz_path: Path, yaml_path: Path) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            npz_path,
            mu_z=self.mu_z,
            inv_cov_z=self.inv_cov_z,
            val_mse_sorted=self.val_mse_sorted,
            val_maha_sorted=self.val_maha_sorted,
        )
        meta: dict[str, Any] = {
            "threshold_combined": round(self.threshold, 5),
            "mu_mse": round(self.mu_mse, 6),
            "sigma_mse": round(self.sigma_mse, 6),
            "k_sigma_3": round(self.mu_mse + 3.0 * self.sigma_mse, 6),
            "p98_mse": round(float(np.percentile(self.val_mse_sorted, 98)), 6),
            "p99_mse": round(float(np.percentile(self.val_mse_sorted, 99)), 6),
        }
        yaml_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, npz_path: Path, yaml_path: Path) -> NoveltyDetector:
        arrs = np.load(npz_path)
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return cls(
            mu_z=arrs["mu_z"],
            inv_cov_z=arrs["inv_cov_z"],
            val_mse_sorted=arrs["val_mse_sorted"],
            val_maha_sorted=arrs["val_maha_sorted"],
            threshold=float(meta["threshold_combined"]),
            mu_mse=float(meta["mu_mse"]),
            sigma_mse=float(meta["sigma_mse"]),
        )