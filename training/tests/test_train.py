import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from data import SequenceDataset
from train import train, evaluate
from model import MicroRNN


def make_synthetic_loaders(n_train=500, n_val=100, seq_len=5, n_features=2,
                           batch_size=32, learnable=True):
    """
    Create synthetic dataloaders.
    If learnable=True, target correlates with features (model should learn).
    """
    torch.manual_seed(42)

    def make_data(n):
        X = torch.randn(n, seq_len, n_features)
        if learnable:
            # Target is 1 if mean of last timestep features > 0
            signal = X[:, -1, :].mean(dim=1)
            y = (signal > 0).float()
        else:
            y = torch.randint(0, 2, (n,)).float()
        return X, y

    train_X, train_y = make_data(n_train)
    val_X, val_y = make_data(n_val)
    test_X, test_y = make_data(n_val)

    train_ds = TensorDataset(train_X, train_y)
    val_ds = TensorDataset(val_X, val_y)
    test_ds = TensorDataset(test_X, test_y)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
        DataLoader(test_ds, batch_size=batch_size),
    )


class TestEvaluate:
    def test_returns_metrics(self):
        config = Config(hidden_dim=4, features=["a", "b"])
        model = MicroRNN(config)
        _, val_loader, _ = make_synthetic_loaders(n_features=2)
        criterion = torch.nn.BCEWithLogitsLoss()
        metrics = evaluate(model, val_loader, criterion, torch.device("cpu"))
        assert "loss" in metrics
        assert "acc" in metrics
        assert 0 <= metrics["acc"] <= 1
        assert metrics["loss"] >= 0


class TestTrain:
    def test_loss_decreases_on_learnable_data(self, tmp_path):
        config = Config(
            hidden_dim=8, n_layers=1, bias=False,
            features=["a", "b"], epochs=30, patience=30,
            lr=1e-2, batch_size=32, seq_len=5,
            run_name="test_learnable", runs_dir=str(tmp_path / "runs"),
            plot_every=100,  # don't plot during test
        )
        train_loader, val_loader, test_loader = make_synthetic_loaders(
            n_features=2, learnable=True, seq_len=5
        )
        balance = {"pos_ratio": 0.5, "pos_weight": 1.0, "n_samples": 500,
                    "n_positive": 250, "n_negative": 250}
        results = train(config, train_loader, val_loader, test_loader, balance)

        assert results["best_val_acc"] > 0.55, \
            f"Model should learn synthetic data, got {results['best_val_acc']:.1%}"

    def test_artifacts_created(self, tmp_path):
        config = Config(
            hidden_dim=4, features=["a"], epochs=3, patience=3,
            run_name="test_artifacts", runs_dir=str(tmp_path / "runs"),
            plot_every=1, seq_len=5,
        )
        train_loader, val_loader, test_loader = make_synthetic_loaders(
            n_features=1, seq_len=5
        )
        balance = {"pos_ratio": 0.5, "pos_weight": 1.0, "n_samples": 500,
                    "n_positive": 250, "n_negative": 250}
        results = train(config, train_loader, val_loader, test_loader, balance)

        run_dir = Path(results["run_dir"])
        assert (run_dir / "config.json").exists()
        assert (run_dir / "training_log.csv").exists()
        assert (run_dir / "dashboard.png").exists()
        assert (run_dir / "model_best.pt").exists()

    def test_early_stopping(self, tmp_path):
        config = Config(
            hidden_dim=4, features=["a"], epochs=200, patience=5,
            run_name="test_early_stop", runs_dir=str(tmp_path / "runs"),
            plot_every=100, seq_len=5, lr=1e-2,
        )
        # Random data: model should plateau quickly and early-stop
        train_loader, val_loader, test_loader = make_synthetic_loaders(
            n_features=1, seq_len=5, learnable=False
        )
        balance = {"pos_ratio": 0.5, "pos_weight": 1.0, "n_samples": 500,
                    "n_positive": 250, "n_negative": 250}
        results = train(config, train_loader, val_loader, test_loader, balance)

        assert results["epochs_trained"] < 200, "Should have early-stopped"

    def test_results_dict_complete(self, tmp_path):
        config = Config(
            hidden_dim=4, features=["a"], epochs=2, patience=5,
            run_name="test_results", runs_dir=str(tmp_path / "runs"),
            plot_every=100, seq_len=5,
        )
        train_loader, val_loader, test_loader = make_synthetic_loaders(
            n_features=1, seq_len=5
        )
        balance = {"pos_ratio": 0.5, "pos_weight": 1.0, "n_samples": 500,
                    "n_positive": 250, "n_negative": 250}
        results = train(config, train_loader, val_loader, test_loader, balance)

        required_keys = ["best_val_loss", "best_val_acc", "best_epoch",
                         "test_loss", "test_acc", "n_params", "epochs_trained", "run_dir"]
        for key in required_keys:
            assert key in results, f"Missing key: {key}"
