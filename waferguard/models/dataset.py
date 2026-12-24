"""Memory-mapped PyTorch Dataset with rotation/flip augmentations (PRD Sec 6.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from waferguard.config import KNOWN_CLASSES

CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(KNOWN_CLASSES)}


class MemmapWaferDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Reads one wafer row at a time from uint8 memmap (keeps RAM flat)."""

    def __init__(
        self,
        memmap_path: Path,
        index_df: pd.DataFrame,
        sensor_matrix: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.memmap_path = str(memmap_path)
        self._mm: np.ndarray | None = None
        self.rows = index_df["row"].to_numpy(dtype=np.int64)
        self.labels = np.array(
            [CLASS_TO_IDX.get(str(c), -1) for c in index_df["failure_type"]],
            dtype=np.int64,
        )
        self.severities = (index_df["fail_ratio"].to_numpy(dtype=np.float32) * 100.0).astype(np.float32)
        self.sensors = sensor_matrix.astype(np.float32)
        self.augment = augment

    def _get_mm(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.load(self.memmap_path, mmap_mode="r")
        return self._mm

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mm = self._get_mm()
        raw = np.array(mm[self.rows[idx]], dtype=np.float32)
        # Scale Ch2 radial mask from [0, 255] to [0, 1]; Ch0/Ch1 are already 0/1
        raw[2] = raw[2] / 255.0

        if self.augment:
            k = int(np.random.randint(0, 4))
            if k > 0:
                raw = np.rot90(raw, k=k, axes=(1, 2)).copy()
            if np.random.random() < 0.5:
                raw = np.flip(raw, axis=2).copy()
            if np.random.random() < 0.5:
                raw = np.flip(raw, axis=1).copy()

        x = torch.from_numpy(raw)
        s = torch.from_numpy(self.sensors[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        sev = torch.tensor(self.severities[idx], dtype=torch.float32)
        return x, s, y, sev


def iter_wafer_batches(
    memmap_path: Path,
    index_df: pd.DataFrame,
    sensor_matrix: np.ndarray,
    batch_size: int = 256,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, np.ndarray, list[str]]]:
    """Generator yielding (x_batch, sensor_batch, labels, wafer_ids) with flat RSS."""
    mm = np.load(str(memmap_path), mmap_mode="r")
    rows = index_df["row"].to_numpy(dtype=np.int64)
    wafer_ids = index_df["wafer_id"].astype(str).tolist()
    labels = np.array([CLASS_TO_IDX.get(str(c), -1) for c in index_df["failure_type"]], dtype=np.int64)

    n = len(rows)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = np.array(mm[rows[start:end]], dtype=np.float32)
        chunk[:, 2, :, :] /= 255.0
        x_t = torch.from_numpy(chunk)
        s_t = torch.from_numpy(sensor_matrix[start:end].astype(np.float32))
        yield x_t, s_t, labels[start:end], wafer_ids[start:end]