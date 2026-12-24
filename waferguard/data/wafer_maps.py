"""WM-811K wafer-map loader / physics-accurate generator writing uint8 memmap (PRD Sec 4.2)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.config import KNOWN_CLASSES, ZERO_DAY_CLASSES, get_settings


def _build_radial_grid(size: int = 64) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Return normalized radius r_hat in [0, 1], angle theta in (-pi, pi], and circular wafer mask."""
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - c).astype(np.float32)
    y = (c - yy).astype(np.float32)
    r = np.sqrt(x * x + y * y)
    r_max = float(c)
    r_hat = r / r_max
    mask = r_hat <= 1.0
    theta = np.arctan2(y, x).astype(np.float32)
    return r_hat, theta, mask


def _resize_nearest(wafer_map: npt.NDArray[np.uint8], target: int = 64) -> npt.NDArray[np.uint8]:
    """Vectorised nearest-neighbour resize keeping die states strictly in {0, 1, 2}."""
    h, w = wafer_map.shape
    row_idx = np.linspace(0, h - 1, target).round().astype(np.intp)
    col_idx = np.linspace(0, w - 1, target).round().astype(np.intp)
    return wafer_map[np.ix_(row_idx, col_idx)]


def _to_3channel(
    map_64: npt.NDArray[np.uint8], r_hat_u8: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Build [3, 64, 64] uint8 tensor: Ch0=pass, Ch1=fail, Ch2=radial mask."""
    ch0 = (map_64 == 1).astype(np.uint8)
    ch1 = (map_64 == 2).astype(np.uint8)
    ch2 = np.where(map_64 > 0, r_hat_u8, 0).astype(np.uint8)
    return np.stack([ch0, ch1, ch2], axis=0)


def _synthesize_pattern_map(
    pattern: str,
    rng: np.random.Generator,
    r_hat: npt.NDArray[np.float32],
    theta: npt.NDArray[np.float32],
    mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.uint8]:
    """Generate a physics-faithful 64x64 wafer map (0=no die, 1=pass, 2=fail)."""
    # Baseline random background fail noise (~2%)
    fail = (rng.random(r_hat.shape) < 0.02) & mask

    if pattern == "Center":
        rad = rng.uniform(0.22, 0.38)
        fail |= (r_hat <= rad) & (rng.random(r_hat.shape) < 0.78) & mask
    elif pattern == "Donut":
        r_lo = rng.uniform(0.35, 0.45)
        r_hi = r_lo + rng.uniform(0.20, 0.28)
        fail |= (r_hat >= r_lo) & (r_hat <= r_hi) & (rng.random(r_hat.shape) < 0.78) & mask
    elif pattern == "Edge-Ring":
        r_lo = rng.uniform(0.80, 0.87)
        fail |= (r_hat >= r_lo) & (rng.random(r_hat.shape) < 0.82) & mask
    elif pattern == "Edge-Loc":
        angle0 = rng.uniform(-np.pi, np.pi)
        ang_diff = np.abs(np.arctan2(np.sin(theta - angle0), np.cos(theta - angle0)))
        fail |= (r_hat >= 0.78) & (ang_diff <= 0.45) & (rng.random(r_hat.shape) < 0.84) & mask
    elif pattern == "Loc":
        cx = rng.uniform(-0.45, 0.45)
        cy = rng.uniform(-0.45, 0.45)
        xx = r_hat * np.cos(theta)
        yy = r_hat * np.sin(theta)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        fail |= (dist <= rng.uniform(0.18, 0.28)) & (rng.random(r_hat.shape) < 0.82) & mask
    elif pattern == "Scratch":
        angle = rng.uniform(0.0, np.pi)
        offset = rng.uniform(-0.35, 0.35)
        xx = r_hat * np.cos(theta)
        yy = r_hat * np.sin(theta)
        perp = np.abs(xx * np.sin(angle) - yy * np.cos(angle) - offset)
        along = xx * np.cos(angle) + yy * np.sin(angle)
        a_lo = rng.uniform(-0.85, -0.2)
        a_hi = a_lo + rng.uniform(0.75, 1.35)
        fail |= (perp <= 0.045) & (along >= a_lo) & (along <= a_hi) & (rng.random(r_hat.shape) < 0.90) & mask
    elif pattern == "Near-full":
        fail |= (rng.random(r_hat.shape) < rng.uniform(0.72, 0.88)) & mask
    elif pattern == "Random":
        fail |= (rng.random(r_hat.shape) < rng.uniform(0.28, 0.42)) & mask

    wmap = np.zeros(r_hat.shape, dtype=np.uint8)
    wmap[mask] = 1
    wmap[fail] = 2
    return wmap


def build_wafer_maps(n_lots: int | None = None, wafers_per_lot: int | None = None) -> tuple[Path, Path]:
    """Create wafer_maps.npy (uint8 memmap [N,3,64,64]) and wafer_maps_index.parquet."""
    settings = get_settings()
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    memmap_path = settings.data_processed_dir / "wafer_maps.npy"
    index_path = settings.data_processed_dir / "wafer_maps_index.parquet"

    rng = np.random.default_rng(settings.seed)
    total_lots = n_lots or settings.synthetic_n_lots
    w_per_lot = wafers_per_lot or settings.wafers_per_lot
    total_wafers = total_lots * w_per_lot

    # Lot-level dominant pattern distribution (imbalanced like WM-811K, plus zero-day lots)
    lot_patterns = [
        ("none", 0.48),
        ("Edge-Ring", 0.11),
        ("Center", 0.08),
        ("Edge-Loc", 0.08),
        ("Loc", 0.08),
        ("Donut", 0.05),
        ("Scratch", 0.05),
        ("Near-full", 0.035),
        ("Random", 0.035),
    ]
    pat_names = [p[0] for p in lot_patterns]
    pat_probs = np.array([p[1] for p in lot_patterns], dtype=np.float64)
    pat_probs /= pat_probs.sum()

    r_hat, theta, mask = _build_radial_grid(settings.map_size)
    r_hat_u8 = np.clip(np.round(r_hat * 255.0), 0, 255).astype(np.uint8)

    mm = np.lib.format.open_memmap(
        str(memmap_path),
        mode="w+",
        dtype=np.uint8,
        shape=(total_wafers, 3, settings.map_size, settings.map_size),
    )

    # Assign lot-disjoint splits for known-class lots; zero-day classes go to zero_day split
    lot_ids = [f"LOT-{46000 + i:05d}" for i in range(total_lots)]
    lot_dom = rng.choice(pat_names, size=total_lots, p=pat_probs)

    lot_split: dict[int, str] = {}
    for cls_name in KNOWN_CLASSES:
        cls_lots = [i for i, d in enumerate(lot_dom) if d == cls_name]
        rng.shuffle(cls_lots)
        n_c = len(cls_lots)
        n_tr = max(1, int(0.70 * n_c))
        n_va = max(1, int(0.15 * n_c)) if n_c >= 3 else 0
        for rank, idx in enumerate(cls_lots):
            if rank < n_tr:
                lot_split[idx] = "train"
            elif rank < n_tr + n_va:
                lot_split[idx] = "val"
            else:
                lot_split[idx] = "test"
    for i, d in enumerate(lot_dom):
        if d in ZERO_DAY_CLASSES:
            lot_split[i] = "zero_day"

    records: list[dict[str, object]] = []
    row_cursor = 0
    for lot_idx, lot_id in enumerate(lot_ids):
        dom = str(lot_dom[lot_idx])
        split_name = lot_split[lot_idx]
        orig_dim = int(rng.choice([32, 42, 52, 64, 72]))
        for w_idx in range(1, w_per_lot + 1):
            if dom == "none":
                w_pat = "none"
            elif dom in ZERO_DAY_CLASSES:
                w_pat = dom if rng.random() < 0.75 else "none"
            else:
                # 65% of wafers in an excursion lot carry the defect signature
                w_pat = dom if rng.random() < 0.65 else "none"

            wmap_64 = _synthesize_pattern_map(w_pat, rng, r_hat, theta, mask)
            mm[row_cursor] = _to_3channel(wmap_64, r_hat_u8)

            die_count = int((wmap_64 > 0).sum())
            fail_count = int((wmap_64 == 2).sum())
            fail_ratio = float(fail_count / max(die_count, 1))

            records.append(
                {
                    "wafer_id": f"{lot_id}-W{w_idx:02d}",
                    "lot_id": lot_id,
                    "row": np.int32(row_cursor),
                    "failure_type": w_pat,
                    "split": "zero_day" if w_pat in ZERO_DAY_CLASSES else split_name,
                    "die_count": np.int32(die_count),
                    "fail_ratio": np.float32(fail_ratio),
                    "orig_h": np.int16(orig_dim),
                    "orig_w": np.int16(orig_dim),
                }
            )
            row_cursor += 1

    mm.flush()
    del mm

    idx_df = pd.DataFrame(records)
    idx_df["failure_type"] = idx_df["failure_type"].astype("category")
    idx_df["split"] = idx_df["split"].astype("category")
    idx_df.to_parquet(index_path, index=False)

    print(f"[OK] Built memmap {memmap_path} shape=({total_wafers}, 3, 64, 64)")
    print("[OK] Split & class counts:")
    print(pd.crosstab(idx_df["failure_type"], idx_df["split"]))
    return memmap_path, index_path


if __name__ == "__main__":
    build_wafer_maps()