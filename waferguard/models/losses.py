"""Focal Loss, masked reconstruction MSE, and Cost-Weighted Recall (PRD Sec 5.3 & 5.4)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from waferguard.config import KNOWN_CLASSES, SCRAP_COST_WEIGHTS


class FocalLoss(nn.Module):
    """Multi-class Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t).

    Reduces to standard weighted cross-entropy when gamma == 0.0.
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs).clamp(min=1e-8, max=1.0)
        targets = targets.long()

        pt = probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - pt) ** self.gamma
        loss = -focal_weight * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(0, targets)
            loss = loss * alpha_t
        return loss.mean()


def masked_recon_mse(recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Per-sample MSE over Ch0 (pass) and Ch1 (fail) strictly inside wafer mask (Ch2 > 0)."""
    target = x[:, :2, :, :]  # [B, 2, 64, 64]
    wafer_mask = (x[:, 2:3, :, :] > 0.0).float()  # [B, 1, 64, 64]
    sq_err = ((recon - target) ** 2) * wafer_mask
    denom = (wafer_mask.sum(dim=(1, 2, 3)) * 2.0).clamp(min=1.0)
    return sq_err.sum(dim=(1, 2, 3)) / denom


def compute_class_alpha(class_counts: np.ndarray) -> torch.Tensor:
    """Inverse sqrt-frequency class weights normalised to mean 1.0 (PRD Sec 5.3)."""
    safe = np.maximum(class_counts.astype(np.float64), 1.0)
    inv_sqrt = 1.0 / np.sqrt(safe)
    norm = inv_sqrt / inv_sqrt.mean()
    return torch.tensor(norm, dtype=torch.float32)


def cost_weighted_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute CWR = sum(w_c * Recall_c) / sum(w_c) using SOP scrap-cost weights."""
    num = 0.0
    den = 0.0
    for idx, cls_name in enumerate(KNOWN_CLASSES):
        mask = y_true == idx
        if not np.any(mask):
            continue
        rec = float(np.mean(y_pred[mask] == idx))
        w = SCRAP_COST_WEIGHTS[cls_name]
        num += w * rec
        den += w
    return float(num / max(den, 1e-12))