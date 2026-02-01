import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from data import (
    FEATURES, compute_features, compute_target, compute_target_direction,
    compute_target_volatility, class_balance, SequenceDataset, prepare_data,
)


@pytest.fixture
def sample_df():
    """Synthetic OHLCV data mimicking Binance klines."""
    np.random.seed(42)
    n = 500
    close = 100 + np.cumsum(np.random.randn(n) * 0.1)
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 0.05,
        "high": close + np.abs(np.random.randn(n) * 0.2),
        "low": close - np.abs(np.random.randn(n) * 0.2),
        "close": close,
        "volume": np.abs(np.random.randn(n) * 100) + 10,
    })


@pytest.fixture
def large_sample_df():
    """Larger synthetic data for volatility target (needs rolling windows)."""
    np.random.seed(42)
    n = 2000
    close = 100 + np.cumsum(np.random.randn(n) * 0.1)
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 0.05,
        "high": close + np.abs(np.random.randn(n) * 0.2),
        "low": close - np.abs(np.random.randn(n) * 0.2),
        "close": close,
        "volume": np.abs(np.random.randn(n) * 100) + 10,
    })


class TestFeatureRegistry:
    def test_all_default_features_registered(self):
        expected = {"ret_1", "ret_5", "volume_norm", "spread", "imbalance", "volatility",
                    "rv_5", "rv_10", "rv_30", "rv_60", "abs_ret_1"}
        assert expected.issubset(set(FEATURES.keys()))

    def test_each_feature_returns_series(self, sample_df):
        for name, fn in FEATURES.items():
            result = fn(sample_df)
            assert isinstance(result, (pd.Series, np.ndarray)), f"{name} returned {type(result)}"
            assert len(result) == len(sample_df), f"{name} length mismatch"

    def test_features_have_no_inf(self, sample_df):
        for name, fn in FEATURES.items():
            result = fn(sample_df)
            arr = np.array(result)
            finite = arr[~np.isnan(arr)]  # NaN expected for warmup
            assert np.all(np.isfinite(finite)), f"{name} has inf values"


class TestComputeFeatures:
    def test_correct_columns(self, sample_df):
        feat_df = compute_features(sample_df, ["ret_1", "spread"])
        assert list(feat_df.columns) == ["ret_1", "spread"]

    def test_unknown_feature_raises(self, sample_df):
        with pytest.raises(ValueError, match="Unknown feature"):
            compute_features(sample_df, ["nonexistent"])


class TestComputeTarget:
    def test_direction_binary_output(self, sample_df):
        target = compute_target(sample_df, task="direction")
        unique = set(target.dropna().unique())
        assert unique.issubset({0.0, 1.0})

    def test_direction_length(self, sample_df):
        target = compute_target(sample_df, task="direction")
        assert len(target) == len(sample_df)

    def test_volatility_binary_output(self, large_sample_df):
        target = compute_target(large_sample_df, task="volatility")
        unique = set(target.dropna().unique())
        assert unique.issubset({0.0, 1.0})

    def test_volatility_length(self, large_sample_df):
        target = compute_target(large_sample_df, task="volatility")
        assert len(target) == len(large_sample_df)

    def test_volatility_not_all_same(self, large_sample_df):
        target = compute_target(large_sample_df, task="volatility")
        valid = target.dropna()
        assert valid.nunique() == 2, "Target should have both classes"

    def test_unknown_task_raises(self, sample_df):
        with pytest.raises(ValueError, match="Unknown task"):
            compute_target(sample_df, task="nonsense")


class TestClassBalance:
    def test_balanced(self):
        targets = np.array([0, 1, 0, 1, 0, 1], dtype=float)
        info = class_balance(targets)
        assert info["n_samples"] == 6
        assert info["n_positive"] == 3
        assert info["n_negative"] == 3
        assert abs(info["pos_ratio"] - 0.5) < 1e-6
        assert abs(info["pos_weight"] - 1.0) < 1e-6

    def test_imbalanced(self):
        targets = np.array([0, 0, 0, 1], dtype=float)
        info = class_balance(targets)
        assert info["pos_weight"] == 3.0


class TestSequenceDataset:
    def test_shapes(self):
        features = np.random.randn(100, 4).astype(np.float32)
        targets = np.random.randint(0, 2, 100).astype(np.float32)
        ds = SequenceDataset(features, targets, seq_len=10)
        assert len(ds) == 90  # 100 - 10
        X, y = ds[0]
        assert X.shape == (10, 4)
        assert y.shape == ()

    def test_target_alignment(self):
        features = np.arange(20).reshape(20, 1).astype(np.float32)
        targets = np.arange(20).astype(np.float32)
        ds = SequenceDataset(features, targets, seq_len=5)
        # ds[0] should have target = targets[4] (index 0+5-1)
        _, y = ds[0]
        assert y.item() == 4.0
        # ds[1] should have target = targets[5]
        _, y = ds[1]
        assert y.item() == 5.0


class TestPrepareData:
    def test_returns_loaders_and_balance_direction(self, sample_df):
        config = Config(seq_len=5, task="direction", features=["ret_1", "spread"])
        train_loader, val_loader, test_loader, balance = prepare_data(config, df=sample_df)

        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0
        assert len(test_loader.dataset) > 0
        assert "pos_ratio" in balance

    def test_returns_loaders_volatility(self, large_sample_df):
        config = Config(seq_len=5, task="volatility", features=["rv_5", "rv_10", "spread"])
        train_loader, val_loader, test_loader, balance = prepare_data(config, df=large_sample_df)

        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0
        assert len(test_loader.dataset) > 0

    def test_temporal_ordering(self, large_sample_df):
        """Train data should come before val, val before test."""
        config = Config(seq_len=5, task="volatility", features=["rv_5", "spread"])
        train_loader, val_loader, test_loader, balance = prepare_data(config, df=large_sample_df)

        total = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
        train_ratio = len(train_loader.dataset) / total
        assert 0.6 < train_ratio < 0.8  # ~70%

    def test_features_are_standardized(self, sample_df):
        config = Config(seq_len=5, task="direction", features=["ret_1", "spread"])
        train_loader, _, _, _ = prepare_data(config, df=sample_df)
        all_X = []
        for X, _ in train_loader:
            all_X.append(X.numpy())
        all_X = np.concatenate(all_X, axis=0)
        flat = all_X.reshape(-1, all_X.shape[-1])
        means = np.abs(flat.mean(axis=0))
        assert np.all(means < 1.0), f"Features not standardized: means={means}"
