import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "training"))

from config import Config
from model import MicroRNN
from sparsifier import MagnitudePruner
from run import sparsify, evaluate


def make_synthetic_loaders(n_train=500, n_val=100, seq_len=5, n_features=2,
                           batch_size=32):
    torch.manual_seed(42)

    def make_data(n):
        X = torch.randn(n, seq_len, n_features)
        signal = X[:, -1, :].mean(dim=1)
        y = (signal > 0).float()
        return X, y

    train_X, train_y = make_data(n_train)
    val_X, val_y = make_data(n_val)
    test_X, test_y = make_data(n_val)

    return (
        DataLoader(TensorDataset(train_X, train_y), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(val_X, val_y), batch_size=batch_size),
        DataLoader(TensorDataset(test_X, test_y), batch_size=batch_size),
    )


def pretrain_model(config, train_loader, val_loader, epochs=20):
    """Quick pretrain so we have a model with learned weights."""
    model = MicroRNN(config)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
    return model


class TestSparsifyRun:
    def test_sparsification_produces_artifacts(self, tmp_path):
        config = Config(hidden_dim=4, features=["a", "b"])
        train_loader, val_loader, test_loader = make_synthetic_loaders(n_features=2)
        model = pretrain_model(config, train_loader, val_loader)

        pruner = MagnitudePruner(model, target_sparsity=0.5,
                                 prune_every=5, prune_count=1)
        out_dir = tmp_path / "sparse_run"
        results = sparsify(
            model, pruner, train_loader, val_loader, test_loader,
            lr=1e-3, epochs=5, out_dir=out_dir,
        )

        assert (out_dir / "sparsify_log.csv").exists()
        assert (out_dir / "model_sparse_best.pt").exists()
        assert (out_dir / "model_sparse_final.pt").exists()
        assert (out_dir / "masks.pt").exists()

    def test_sparsity_increases(self, tmp_path):
        config = Config(hidden_dim=4, features=["a", "b"])
        train_loader, val_loader, _ = make_synthetic_loaders(n_features=2)
        model = pretrain_model(config, train_loader, val_loader)

        pruner = MagnitudePruner(model, target_sparsity=0.5,
                                 prune_every=1, prune_count=2)
        results = sparsify(
            model, pruner, train_loader, val_loader,
            lr=1e-3, epochs=10, out_dir=tmp_path / "sp",
        )

        assert results["final_sparsity"] >= 0.4  # should reach near target

    def test_results_dict_complete(self, tmp_path):
        config = Config(hidden_dim=4, features=["a", "b"])
        train_loader, val_loader, test_loader = make_synthetic_loaders(n_features=2)
        model = pretrain_model(config, train_loader, val_loader)

        pruner = MagnitudePruner(model, target_sparsity=0.3,
                                 prune_every=5, prune_count=1)
        results = sparsify(
            model, pruner, train_loader, val_loader, test_loader,
            lr=1e-3, epochs=3, out_dir=tmp_path / "sp",
        )

        required = ["baseline_val_acc", "best_val_acc", "test_acc",
                     "final_sparsity", "n_active", "n_total", "out_dir"]
        for key in required:
            assert key in results, f"Missing key: {key}"

    def test_masked_weights_stay_zero(self, tmp_path):
        config = Config(hidden_dim=4, features=["a", "b"])
        train_loader, val_loader, _ = make_synthetic_loaders(n_features=2)
        model = pretrain_model(config, train_loader, val_loader)

        pruner = MagnitudePruner(model, target_sparsity=0.5,
                                 prune_every=1, prune_count=2)
        sparsify(
            model, pruner, train_loader, val_loader,
            lr=1e-3, epochs=10, out_dir=tmp_path / "sp",
        )

        # Verify that masked weights are actually zero
        for name, param in model.named_parameters():
            mask = pruner.masks[name]
            pruned = (mask == 0)
            if pruned.any():
                assert (param.data[pruned] == 0).all(), \
                    f"Pruned weights in {name} are not zero"

    def test_accuracy_not_destroyed(self, tmp_path):
        """Moderate pruning should not destroy accuracy on learnable data."""
        config = Config(hidden_dim=8, features=["a", "b"])
        train_loader, val_loader, test_loader = make_synthetic_loaders(n_features=2)
        model = pretrain_model(config, train_loader, val_loader, epochs=30)

        # Get baseline
        criterion = nn.BCEWithLogitsLoss()
        baseline = evaluate(model, val_loader, criterion, torch.device("cpu"))

        pruner = MagnitudePruner(model, target_sparsity=0.3,
                                 prune_every=5, prune_count=1)
        results = sparsify(
            model, pruner, train_loader, val_loader, test_loader,
            lr=1e-3, epochs=20, out_dir=tmp_path / "sp",
        )

        # 30% sparsity should not kill a model on easy synthetic data
        assert results["best_val_acc"] > baseline["acc"] * 0.85, \
            f"Accuracy dropped too much: {baseline['acc']:.1%} → {results['best_val_acc']:.1%}"
