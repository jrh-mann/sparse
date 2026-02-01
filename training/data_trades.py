"""
Trade-level data pipeline for order flow prediction.

Downloads and processes Binance aggTrades data. Each sample is a sequence
of N consecutive trades with per-trade features. Target is the direction
of price movement over the next K trades.

Features are registered via decorator, same pattern as data.py.
"""
import io
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

# ---------------------------------------------------------------------------
# Feature registry
# ---------------------------------------------------------------------------

_TRADE_FEATURES = {}


def register_trade_feature(name: str):
    """Decorator to register a trade-level feature function."""
    def decorator(fn):
        _TRADE_FEATURES[name] = fn
        return fn
    return decorator


def available_trade_features() -> List[str]:
    return sorted(_TRADE_FEATURES.keys())


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------

AGG_TRADE_COLS = [
    "agg_trade_id", "price", "qty", "first_trade_id",
    "last_trade_id", "timestamp", "is_buyer_maker", "is_best_match",
]


def load_aggtrades(data_dir: Path, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load aggTrades CSVs (or zips) from a directory, sorted by time."""
    data_dir = Path(data_dir)
    frames = []

    # Try zips first, then csvs
    files = sorted(data_dir.glob("*.zip"))
    if not files:
        files = sorted(data_dir.glob("*.csv"))

    if max_files:
        files = files[:max_files]

    for f in files:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as zf:
                csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                with zf.open(csv_name) as csvf:
                    df = pd.read_csv(csvf, header=None, names=AGG_TRADE_COLS)
        else:
            df = pd.read_csv(f, header=None, names=AGG_TRADE_COLS)
        frames.append(df)
        print(f"  Loaded {f.name}: {len(df):,} trades")

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Total: {len(df):,} trades over {len(files)} files")
    return df


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_trade_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """
    Compute requested features from raw aggTrades DataFrame.

    Returns DataFrame with one row per trade, columns = requested features.
    First few rows may be NaN due to rolling/diff operations.
    """
    result = pd.DataFrame(index=df.index)

    # Pre-compute commonly needed intermediates
    df = df.copy()
    df["sign"] = np.where(df["is_buyer_maker"], -1.0, 1.0)
    df["dt_ms"] = df["timestamp"].diff().fillna(0).clip(lower=0)
    df["log_price"] = np.log(df["price"])
    df["tick_ret"] = df["price"].diff()
    df["log_ret"] = df["log_price"].diff()

    for feat_name in features:
        if feat_name not in _TRADE_FEATURES:
            raise ValueError(f"Unknown trade feature: {feat_name}. "
                             f"Available: {available_trade_features()}")
        result[feat_name] = _TRADE_FEATURES[feat_name](df)

    return result


# --- Core order flow features ---

@register_trade_feature("sign")
def _sign(df):
    """Trade direction: +1 buyer aggressor, -1 seller aggressor."""
    return df["sign"]


@register_trade_feature("signed_qty")
def _signed_qty(df):
    """Signed trade size in BTC."""
    return df["sign"] * df["qty"]


@register_trade_feature("signed_usd")
def _signed_usd(df):
    """Signed trade size in USD."""
    return df["sign"] * df["qty"] * df["price"]


@register_trade_feature("log_qty")
def _log_qty(df):
    """Log trade size (unsigned)."""
    return np.log1p(df["qty"])


# --- Price features ---

@register_trade_feature("tick_return")
def _tick_return(df):
    """Price change from previous trade."""
    return df["tick_ret"]


@register_trade_feature("log_return")
def _log_return(df):
    """Log return from previous trade."""
    return df["log_ret"]


@register_trade_feature("vwap_dev")
def _vwap_dev(df):
    """Deviation of price from rolling 100-trade VWAP."""
    dollar_vol = (df["price"] * df["qty"]).rolling(100, min_periods=1).sum()
    cum_qty = df["qty"].rolling(100, min_periods=1).sum()
    vwap = dollar_vol / cum_qty
    return (df["price"] - vwap) / vwap


# --- Time features ---

@register_trade_feature("log_dt")
def _log_dt(df):
    """Log inter-arrival time (ms). Captures trade urgency/clustering."""
    return np.log1p(df["dt_ms"])


@register_trade_feature("time_of_day")
def _time_of_day(df):
    """Hour of day normalized to [-1, 1]. Captures intraday seasonality."""
    hour = (df["timestamp"] % (24 * 3600 * 1000)) / (3600 * 1000)
    return (hour / 12.0) - 1.0


# --- Running/contextual features ---

@register_trade_feature("cum_ofi")
def _cum_ofi(df):
    """Cumulative order flow imbalance (rolling 50-trade mean of signs)."""
    return df["sign"].rolling(50, min_periods=1).mean()


@register_trade_feature("flow_imbalance_20")
def _flow_imbalance_20(df):
    """Rolling 20-trade buy fraction."""
    buys = (df["sign"] > 0).astype(float)
    return buys.rolling(20, min_periods=1).mean() - 0.5


@register_trade_feature("relative_size")
def _relative_size(df):
    """Trade size relative to rolling 100-trade mean."""
    rolling_mean = df["qty"].rolling(100, min_periods=1).mean()
    return df["qty"] / rolling_mean


@register_trade_feature("kyle_lambda")
def _kyle_lambda(df):
    """
    Rolling estimate of price impact (Kyle's lambda).
    = rolling covariance(return, signed_flow) / rolling var(signed_flow)
    over 100-trade windows.
    """
    signed_flow = df["sign"] * df["qty"]
    ret = df["log_ret"].fillna(0)
    cov = ret.rolling(100, min_periods=20).cov(signed_flow)
    var = signed_flow.rolling(100, min_periods=20).var()
    lam = cov / var.replace(0, np.nan)
    return lam.fillna(0)


# ---------------------------------------------------------------------------
# Target computation
# ---------------------------------------------------------------------------

def compute_trade_target(df: pd.DataFrame, horizon: int = 20) -> pd.Series:
    """
    Binary target: does mid-price go up over the next `horizon` trades?

    Uses trade price as proxy for mid (aggTrades alternate sides, so on
    average the trade price oscillates around mid).

    Returns: Series of 0/1 floats. Last `horizon` rows will be NaN.
    """
    future_price = df["price"].shift(-horizon)
    direction = (future_price > df["price"]).astype(float)
    return direction


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------

class TradeSequenceDataset(Dataset):
    """
    Lazy dataset that slices sequences from a flat feature array on the fly.
    Stores only the flat arrays (~1GB for 35M trades × 8 features) instead of
    materializing all overlapping sequences (~40GB).
    """

    def __init__(self, feat_arr: np.ndarray, tgt_arr: np.ndarray,
                 indices: np.ndarray, seq_len: int):
        """
        Args:
            feat_arr: (N_trades, n_features) float32, already normalized
            tgt_arr: (N_trades,) float32 targets
            indices: array of valid start indices for this split
            seq_len: sequence length
        """
        self.feat_arr = feat_arr
        self.tgt_arr = tgt_arr
        self.indices = indices
        self.seq_len = seq_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        end = start + self.seq_len
        X = torch.from_numpy(self.feat_arr[start:end])
        y = torch.tensor(self.tgt_arr[end - 1], dtype=torch.float32)
        return X, y.unsqueeze(-1)


def _build_valid_indices(feat_arr: np.ndarray, tgt_arr: np.ndarray,
                         seq_len: int, stride: int) -> np.ndarray:
    """Find all valid start indices for sequences (no NaN in window)."""
    valid = ~(np.isnan(feat_arr).any(axis=1) | np.isnan(tgt_arr))

    # Use cumsum trick: a window is valid iff sum of valid flags == seq_len
    cumvalid = np.concatenate([[0], np.cumsum(valid)])
    window_sums = cumvalid[seq_len:] - cumvalid[:-seq_len]

    all_valid_starts = np.where(window_sums == seq_len)[0]

    # Apply stride
    if stride > 1:
        all_valid_starts = all_valid_starts[::stride]

    return all_valid_starts


def prepare_trade_data(
    data_dir: Path,
    features: List[str],
    seq_len: int = 50,
    horizon: int = 20,
    stride: int = 10,
    batch_size: int = 256,
    max_files: Optional[int] = None,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Memory-efficient pipeline: load → features → target → normalize flat array
    → build lazy datasets that slice sequences on the fly.

    Peak memory: ~1-2GB for 35M trades (vs ~40GB materializing all sequences).
    """
    # Load raw data
    print("Loading aggTrades...")
    df = load_aggtrades(data_dir, max_files=max_files)

    # Compute features and target
    print(f"Computing features: {features}")
    feat_df = compute_trade_features(df, features)
    target = compute_trade_target(df, horizon=horizon)

    # Convert to flat arrays (this is all we keep in memory)
    feat_arr = feat_df.values.astype(np.float32)
    tgt_arr = target.values.astype(np.float32)
    del df, feat_df, target  # free DataFrames

    # Build valid start indices
    print(f"Building sequence indices (seq_len={seq_len}, stride={stride})...")
    all_indices = _build_valid_indices(feat_arr, tgt_arr, seq_len, stride)
    print(f"Total valid sequences: {len(all_indices):,}")

    # Temporal split on indices
    n = len(all_indices)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_idx = all_indices[:n_train]
    val_idx = all_indices[n_train:n_train + n_val]
    test_idx = all_indices[n_train + n_val:]

    # Normalize features using training set statistics
    # Compute stats from training region of the flat array
    train_start = train_idx[0]
    train_end = train_idx[-1] + seq_len
    train_region = feat_arr[train_start:train_end]
    mu = np.nanmean(train_region, axis=0)
    sigma = np.nanstd(train_region, axis=0)
    sigma[sigma < 1e-8] = 1.0

    # Normalize in-place
    feat_arr -= mu
    feat_arr /= sigma

    # Class balance from training targets
    train_targets = tgt_arr[[idx + seq_len - 1 for idx in train_idx]]
    valid_train = train_targets[~np.isnan(train_targets)]
    pos_rate = float(valid_train.mean())
    balance = {"pos_rate": pos_rate, "pos_weight": (1 - pos_rate) / max(pos_rate, 1e-6)}

    print(f"Data: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}")
    print(f"Class balance (train): {pos_rate:.1%} positive")
    mem_mb = feat_arr.nbytes / 1e6
    print(f"Feature array: {mem_mb:.0f} MB in memory")

    # Lazy datasets
    train_ds = TradeSequenceDataset(feat_arr, tgt_arr, train_idx, seq_len)
    val_ds = TradeSequenceDataset(feat_arr, tgt_arr, val_idx, seq_len)
    test_ds = TradeSequenceDataset(feat_arr, tgt_arr, test_idx, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, balance
