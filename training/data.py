import io
import zipfile
from pathlib import Path
from typing import Dict, Tuple, Callable

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import Dataset, DataLoader

from config import Config

# ---------------------------------------------------------------------------
# Feature registry
# ---------------------------------------------------------------------------

FEATURES: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {}


def register(name: str):
    def decorator(fn):
        FEATURES[name] = fn
        return fn
    return decorator


@register("ret_1")
def _ret_1(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(1))


@register("ret_5")
def _ret_5(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(5))


@register("volume_norm")
def _volume_norm(df: pd.DataFrame) -> pd.Series:
    ema = df["volume"].ewm(span=20, adjust=False).mean()
    return df["volume"] / (ema + 1e-10)


@register("spread")
def _spread(df: pd.DataFrame) -> pd.Series:
    return (df["high"] - df["low"]) / (df["close"] + 1e-10)


@register("imbalance")
def _imbalance(df: pd.DataFrame) -> pd.Series:
    return (df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-10)


@register("volatility")
def _volatility(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["close"] / df["close"].shift(1))
    return ret.rolling(10).std()


# --- Volatility forecasting features (HAR-style) ---

@register("rv_5")
def _rv_5(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["close"] / df["close"].shift(1))
    return (ret ** 2).rolling(5).sum().pipe(np.sqrt)


@register("rv_10")
def _rv_10(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["close"] / df["close"].shift(1))
    return (ret ** 2).rolling(10).sum().pipe(np.sqrt)


@register("rv_30")
def _rv_30(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["close"] / df["close"].shift(1))
    return (ret ** 2).rolling(30).sum().pipe(np.sqrt)


@register("rv_60")
def _rv_60(df: pd.DataFrame) -> pd.Series:
    ret = np.log(df["close"] / df["close"].shift(1))
    return (ret ** 2).rolling(60).sum().pipe(np.sqrt)


@register("abs_ret_1")
def _abs_ret_1(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(1)).abs()


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "n_trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

DATA_DIR = Path("data")


def download_klines(symbol: str = "BTCUSDT", interval: str = "1m",
                    months: list = None) -> pd.DataFrame:
    """Download monthly kline ZIPs from data.binance.vision and concatenate."""
    if months is None:
        months = [
            "2024-06", "2024-07", "2024-08", "2024-09",
            "2024-10", "2024-11", "2024-12",
        ]

    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for month in months:
        csv_path = raw_dir / f"{symbol}-{interval}-{month}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, header=None, names=KLINE_COLS)
            frames.append(df)
            continue

        url = (
            f"https://data.binance.vision/data/spot/monthly/klines/"
            f"{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
        )
        print(f"Downloading {url} ...")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            fname = zf.namelist()[0]
            with zf.open(fname) as f:
                df = pd.read_csv(f, header=None, names=KLINE_COLS)

        df.to_csv(csv_path, index=False, header=False)
        frames.append(df)
        print(f"  Cached {len(df)} rows → {csv_path}")

    combined = pd.concat(frames, ignore_index=True)
    for col in ["open", "high", "low", "close", "volume"]:
        combined[col] = combined[col].astype(float)
    combined = combined.sort_values("open_time").reset_index(drop=True)
    return combined


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def compute_features(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """Compute requested features and return a clean DataFrame."""
    feat_df = pd.DataFrame(index=df.index)
    for name in feature_names:
        if name not in FEATURES:
            raise ValueError(f"Unknown feature: {name!r}. Available: {list(FEATURES.keys())}")
        feat_df[name] = FEATURES[name](df)
    return feat_df


def compute_target_direction(df: pd.DataFrame) -> pd.Series:
    """Binary target: 1 if next close > current close, else 0."""
    ret_next = np.log(df["close"].shift(-1) / df["close"])
    return (ret_next > 0).astype(float)


def compute_target_volatility(df: pd.DataFrame, horizon: int = 30,
                               median_window: int = 100) -> pd.Series:
    """Binary target: 1 if RV(next horizon bars) > rolling median of RV(horizon)."""
    ret = np.log(df["close"] / df["close"].shift(1))
    # Forward-looking RV: sqrt(sum of squared returns over next `horizon` bars)
    rv_forward = (ret ** 2).rolling(horizon).sum().shift(-horizon).pipe(np.sqrt)
    # Rolling median of historical RV for adaptive threshold
    rv_hist = (ret ** 2).rolling(horizon).sum().pipe(np.sqrt)
    median_rv = rv_hist.rolling(median_window, min_periods=30).median()
    return (rv_forward > median_rv).astype(float)


def compute_target(df: pd.DataFrame, task: str = "volatility", **kwargs) -> pd.Series:
    """Dispatch to the appropriate target function."""
    if task == "direction":
        return compute_target_direction(df)
    elif task == "volatility":
        return compute_target_volatility(df, **kwargs)
    else:
        raise ValueError(f"Unknown task: {task!r}")


def class_balance(targets: np.ndarray) -> dict:
    """Report class balance stats."""
    n_pos = int(targets.sum())
    n_neg = len(targets) - n_pos
    ratio = n_pos / len(targets) if len(targets) > 0 else 0.0
    return {
        "n_samples": len(targets),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "pos_ratio": ratio,
        "pos_weight": n_neg / max(n_pos, 1),
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int):
        """
        features: (N, n_features)
        targets: (N,)
        Creates sequences of length seq_len with target at the last timestep.
        """
        self.seq_len = seq_len
        n = len(features) - seq_len
        self.X = np.zeros((n, seq_len, features.shape[1]), dtype=np.float32)
        self.y = np.zeros(n, dtype=np.float32)
        for i in range(n):
            self.X[i] = features[i: i + seq_len]
            self.y[i] = targets[i + seq_len - 1]
        self.X = torch.from_numpy(self.X)
        self.y = torch.from_numpy(self.y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def prepare_data(config: Config, df: pd.DataFrame = None) -> Tuple[
    DataLoader, DataLoader, DataLoader, dict
]:
    """
    Full pipeline: download (or use provided df) → features → filter → split → loaders.
    Returns (train_loader, val_loader, test_loader, balance_info).
    """
    if df is None:
        df = download_klines()

    # Compute features and target
    feat_df = compute_features(df, config.features)
    target = compute_target(df, task=config.task)

    # Combine, drop NaNs from feature computation warmup
    combined = feat_df.copy()
    combined["_target"] = target
    combined = combined.dropna().reset_index(drop=True)

    features = combined[config.features].values.astype(np.float32)
    targets = combined["_target"].values.astype(np.float32)

    # Filter dead ticks (only for direction task)
    if config.task == "direction":
        if "ret_1" in config.features:
            ret1_idx = config.features.index("ret_1")
            alive = np.abs(features[:, ret1_idx]) >= config.dead_tick_threshold
        else:
            alive = np.ones(len(features), dtype=bool)
        features = features[alive]
        targets = targets[alive]

    # Standardize features (fit on train split only, applied below)
    n = len(features)
    n_train = int(n * config.train_ratio)
    n_val = int(n * config.val_ratio)

    train_mean = features[:n_train].mean(axis=0)
    train_std = features[:n_train].std(axis=0) + 1e-8
    features = (features - train_mean) / train_std

    # Split temporally
    train_feat, train_tgt = features[:n_train], targets[:n_train]
    val_feat, val_tgt = features[n_train:n_train + n_val], targets[n_train:n_train + n_val]
    test_feat, test_tgt = features[n_train + n_val:], targets[n_train + n_val:]

    # Build datasets
    train_ds = SequenceDataset(train_feat, train_tgt, config.seq_len)
    val_ds = SequenceDataset(val_feat, val_tgt, config.seq_len)
    test_ds = SequenceDataset(test_feat, test_tgt, config.seq_len)

    # Balance info (on train set)
    balance = class_balance(train_ds.y.numpy())

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)

    print(f"Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    print(f"Class balance (train): {balance['pos_ratio']:.1%} positive, "
          f"pos_weight={balance['pos_weight']:.3f}")

    return train_loader, val_loader, test_loader, balance
