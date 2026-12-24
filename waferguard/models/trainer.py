"""Joint training pipeline for WaferNetHybrid (PRD Week 2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from waferguard.config import KNOWN_CLASSES, get_settings
from waferguard.models.dataset import CLASS_TO_IDX, MemmapWaferDataset
from waferguard.models.losses import FocalLoss, compute_class_alpha, cost_weighted_recall, masked_recon_mse
from waferguard.models.network import WaferNetHybrid


def train_wafernet(epochs: int = 12, batch_size: int = 64, lr: float = 1e-3, gamma: float = 2.0) -> Path:
    """Train WaferNetHybrid with Focal Loss + masked recon MSE + Huber severity."""
    settings = get_settings()
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)

    proc_dir = settings.data_processed_dir
    memmap_path = proc_dir / "wafer_maps.npy"
    idx_df = pd.read_parquet(proc_dir / "wafer_maps_index.parquet")
    sensor_df = pd.read_parquet(proc_dir / "wafer_sensor_summary.parquet")
    sensor_cols = [c for c in sensor_df.columns if c not in {"wafer_id", "lot_id", "row"}]

    # Split masks (strictly lot-disjoint; zero_day held out)
    train_mask = idx_df["split"].astype(str) == "train"
    val_mask = idx_df["split"].astype(str) == "val"

    train_idx = idx_df[train_mask].reset_index(drop=True)
    val_idx = idx_df[val_mask].reset_index(drop=True)

    # Fit sensor scaler strictly on train split (zero leakage)
    scaler = StandardScaler()
    s_train = scaler.fit_transform(sensor_df.loc[train_mask, sensor_cols].to_numpy(dtype=np.float32))
    s_val = scaler.transform(sensor_df.loc[val_mask, sensor_cols].to_numpy(dtype=np.float32))

    # Class-balanced sampler + Focal Loss alpha
    y_train = np.array([CLASS_TO_IDX[str(c)] for c in train_idx["failure_type"]], dtype=np.int64)
    counts = np.bincount(y_train, minlength=len(KNOWN_CLASSES))
    alpha = compute_class_alpha(counts)

    sample_weights = np.array([1.0 / max(counts[y], 1) for y in y_train], dtype=np.float64)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(y_train),
        replacement=True,
    )

    train_ds = MemmapWaferDataset(memmap_path, train_idx, s_train, augment=True)
    val_ds = MemmapWaferDataset(memmap_path, val_idx, s_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WaferNetHybrid(num_classes=len(KNOWN_CLASSES), sensor_dim=len(sensor_cols)).to(device)
    focal_loss = FocalLoss(gamma=gamma, alpha=alpha).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    print(f"[INFO] Training WaferNetHybrid on {device} | train={len(train_ds)}, val={len(val_ds)}, epochs={epochs}")

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for bx, bs, by, bsev in train_loader:
            bx, bs, by, bsev = bx.to(device), bs.to(device), by.to(device), bsev.to(device)
            optimizer.zero_grad()
            out = model(bx, bs)
            loss_cls = focal_loss(out["logits"], by)
            loss_rec = masked_recon_mse(out["recon"], bx).mean()
            loss_sev = F.huber_loss(out["severity"], bsev, delta=5.0)
            loss = loss_cls + 0.5 * loss_rec + 0.05 * loss_sev
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Validation evaluation
        model.eval()
        preds_all: list[np.ndarray] = []
        y_all: list[np.ndarray] = []
        sev_errs: list[np.ndarray] = []
        with torch.inference_mode():
            for bx, bs, by, bsev in val_loader:
                bx, bs = bx.to(device), bs.to(device)
                out = model(bx, bs)
                preds_all.append(out["logits"].argmax(dim=-1).cpu().numpy())
                y_all.append(by.numpy())
                sev_errs.append(np.abs(out["severity"].cpu().numpy() - bsev.numpy()))

        y_true = np.concatenate(y_all)
        y_pred = np.concatenate(preds_all)
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_cwr = cost_weighted_recall(y_true, y_pred)
        val_sev_mae = float(np.mean(np.concatenate(sev_errs)))

        # Per-class recall for Scratch & Donut
        rec_per_cls = recall_score(y_true, y_pred, labels=list(range(len(KNOWN_CLASSES))), average=None, zero_division=0)
        scratch_rec = float(rec_per_cls[CLASS_TO_IDX["Scratch"]])
        donut_rec = float(rec_per_cls[CLASS_TO_IDX["Donut"]])

        history.append(
            {
                "epoch": float(ep),
                "train_loss": round(tr_loss_sum / max(n_batches, 1), 5),
                "val_macro_f1": round(val_f1, 4),
                "val_cwr": round(val_cwr, 4),
                "val_sev_mae": round(val_sev_mae, 3),
                "scratch_recall": round(scratch_rec, 4),
                "donut_recall": round(donut_rec, 4),
            }
        )
        print(
            f"  Epoch {ep:02d}/{epochs} | Loss={history[-1]['train_loss']:.4f} | "
            f"Val Macro-F1={val_f1:.4f} | CWR={val_cwr:.4f} | "
            f"ScratchRec={scratch_rec:.3f} | DonutRec={donut_rec:.3f} | SevMAE={val_sev_mae:.2f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    model_dir = settings.artifacts_dir / "models" / "v1"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / "wafernet_hybrid.pt"
    torch.save(best_state, ckpt_path)
    joblib.dump({"scaler": scaler, "sensor_cols": sensor_cols}, model_dir / "sensor_scaler.joblib")
    (model_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[OK] Best Val Macro-F1={best_f1:.4f} | Saved checkpoint -> {ckpt_path} ({elapsed:.1f}s)")
    return ckpt_path


if __name__ == "__main__":
    train_wafernet()