"""
FI-2010 Limit Order Book dataset loader.

Data format (transposed): 149 rows × N columns
  Rows 0-39:   LOB features (10 levels × 4: ask_price, ask_vol, bid_price, bid_vol)
  Rows 40-143: Pre-computed features (unused, following DeepLOB convention)
  Rows 144-148: Labels for horizons k=10, 20, 30, 50, 100
  Labels: 1=down, 2=stationary, 3=up

Standard setup (DeepLOB):
  - Use only rows 0-39 (raw LOB)
  - Sliding window T=100
  - Train: training file (days 1-7)
  - Val: test file fold 7 (same fold as train, unseen days)
  - Test: test files fold 8+9 (different folds entirely)
"""
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


HORIZON_MAP = {10: 0, 20: 1, 30: 2, 50: 3, 100: 4}


class FI2010Dataset(Dataset):
    """Lazy sliding-window dataset over FI-2010 LOB data."""

    def __init__(self, features: np.ndarray, labels: np.ndarray, T: int = 100):
        """
        Args:
            features: (N_ticks, 40) float32 — LOB state per tick
            labels: (N_ticks,) int — 0=down, 1=stationary, 2=up
            T: sliding window length
        """
        self.features = features
        self.labels = labels
        self.T = T

    def __len__(self):
        return len(self.features) - self.T + 1

    def __getitem__(self, idx):
        X = torch.from_numpy(self.features[idx:idx + self.T])
        y = torch.tensor(self.labels[idx + self.T - 1], dtype=torch.long)
        return X, y


def _load_raw(data_dir: Path):
    """Load FI-2010 text files, return train_raw, val_raw, test_raw.

    Train: training file (days 1-7)
    Val: test file fold 7 (same fold as train, different days)
    Test: test files fold 8+9 (different folds entirely)
    """
    data_dir = Path(data_dir)

    train_raw = np.loadtxt(data_dir / "Train_Dst_NoAuction_DecPre_CF_7.txt")
    val_raw = np.loadtxt(data_dir / f"Test_Dst_NoAuction_DecPre_CF_7.txt")

    test_parts = []
    for i in [8, 9]:
        test_parts.append(np.loadtxt(data_dir / f"Test_Dst_NoAuction_DecPre_CF_{i}.txt"))
    test_raw = np.hstack(test_parts)

    return train_raw, val_raw, test_raw


def _extract(raw: np.ndarray, horizon: int, n_features: int = 40):
    """Extract features and labels from raw FI-2010 matrix."""
    features = raw[:n_features, :].T.astype(np.float32)  # (N, 40)
    k = HORIZON_MAP[horizon]
    labels = raw[144 + k, :].astype(np.int64) - 1  # 0-indexed: 0=down, 1=stat, 2=up
    return features, labels


def prepare_fi2010(
    data_dir: Path,
    horizon: int = 100,
    T: int = 100,
    batch_size: int = 256,
    n_features: int = 40,
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Load FI-2010 and return train/val/test DataLoaders.

    Args:
        data_dir: path to directory containing the .txt files
        horizon: prediction horizon in ticks (10, 20, 30, 50, 100)
        T: sliding window length
        batch_size: batch size for DataLoaders
        n_features: number of LOB features to use (40 = 10 levels)
    """
    print(f"Loading FI-2010 (horizon={horizon}, T={T}, features={n_features})...")
    train_raw, val_raw, test_raw = _load_raw(data_dir)

    # Extract features and labels
    tr_feat, tr_labels = _extract(train_raw, horizon, n_features)
    val_feat, val_labels = _extract(val_raw, horizon, n_features)
    test_feat, test_labels = _extract(test_raw, horizon, n_features)

    # Normalize using training set statistics
    mu = tr_feat.mean(axis=0)
    sigma = tr_feat.std(axis=0)
    sigma[sigma < 1e-8] = 1.0

    tr_feat = (tr_feat - mu) / sigma
    val_feat = (val_feat - mu) / sigma
    test_feat = (test_feat - mu) / sigma

    # Datasets
    train_ds = FI2010Dataset(tr_feat, tr_labels, T)
    val_ds = FI2010Dataset(val_feat, val_labels, T)
    test_ds = FI2010Dataset(test_feat, test_labels, T)

    print(f"Data: train={len(train_ds):,}, val={len(val_ds):,}, test={len(test_ds):,}")

    # Class balance
    unique, counts = np.unique(tr_labels, return_counts=True)
    balance = dict(zip(unique.tolist(), (counts / counts.sum()).tolist()))
    print(f"Class balance (train): {balance}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    info = {
        "n_features": n_features,
        "n_classes": 3,
        "balance": balance,
        "mu": mu,
        "sigma": sigma,
    }

    return train_loader, val_loader, test_loader, info
