"""
Simple baselines for the volatility task.

Compares: random, majority class, single-feature thresholds, logistic regression.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from config import Config
from data import download_klines, prepare_data
from model import MicroRNN


def evaluate_loader(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            preds = (logits > 0).float()
            correct += (preds == y).sum().item()
            total += len(y)
    return correct / total


def get_all_data(loader):
    """Extract all X, y from a DataLoader."""
    Xs, ys = [], []
    for X, y in loader:
        Xs.append(X)
        ys.append(y)
    return torch.cat(Xs), torch.cat(ys)


if __name__ == "__main__":
    config = Config(
        hidden_dim=16, n_layers=1, bias=False,
        features=["rv_5", "rv_10", "rv_30", "rv_60", "spread", "volume_norm", "abs_ret_1", "ret_1"],
        task="volatility", seq_len=10, batch_size=256,
    )

    df = download_klines()
    train_loader, val_loader, test_loader, balance = prepare_data(config, df=df)

    device = torch.device("cpu")

    # Get raw data
    X_train, y_train = get_all_data(train_loader)
    X_val, y_val = get_all_data(val_loader)
    X_test, y_test = get_all_data(test_loader)

    print(f"Data: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Class balance: train={y_train.mean():.1%}, val={y_val.mean():.1%}, test={y_test.mean():.1%}")

    # --- Baseline 1: Random ---
    print(f"\n{'='*60}")
    print("BASELINE: Random (50%)")
    print(f"  val={50.0:.1f}%  test={50.0:.1f}%")

    # --- Baseline 2: Majority class ---
    majority = y_train.mean().item()
    pred_class = 1.0 if majority > 0.5 else 0.0
    val_maj = (y_val == pred_class).float().mean().item()
    test_maj = (y_test == pred_class).float().mean().item()
    print(f"\nBASELINE: Majority class (predict {'1' if pred_class else '0'})")
    print(f"  val={val_maj:.1%}  test={test_maj:.1%}")

    # --- Baseline 3: Last feature value as predictor (each feature independently) ---
    print(f"\nBASELINE: Single feature threshold (last timestep)")
    feature_names = config.features
    for i, fname in enumerate(feature_names):
        # Use last timestep of each feature
        feat_train = X_train[:, -1, i]
        feat_val = X_val[:, -1, i]
        feat_test = X_test[:, -1, i]

        # Find best threshold on train
        best_acc, best_thresh, best_sign = 0, 0, 1
        for pct in np.linspace(0, 100, 101):
            thresh = np.percentile(feat_train.numpy(), pct)
            for sign in [1, -1]:
                if sign == 1:
                    preds = (feat_train > thresh).float()
                else:
                    preds = (feat_train < thresh).float()
                acc = (preds == y_train.squeeze()).float().mean().item()
                if acc > best_acc:
                    best_acc = acc
                    best_thresh = thresh
                    best_sign = sign

        # Evaluate on val/test
        if best_sign == 1:
            val_preds = (feat_val > best_thresh).float()
            test_preds = (feat_test > best_thresh).float()
        else:
            val_preds = (feat_val < best_thresh).float()
            test_preds = (feat_test < best_thresh).float()

        val_acc = (val_preds == y_val.squeeze()).float().mean().item()
        test_acc = (test_preds == y_test.squeeze()).float().mean().item()
        sign_str = ">" if best_sign == 1 else "<"
        print(f"  {fname:15s}  train={best_acc:.1%}  val={val_acc:.1%}  test={test_acc:.1%}  "
              f"({sign_str} {best_thresh:.4f})")

    # --- Baseline 4: Linear model (logistic regression on last timestep) ---
    print(f"\nBASELINE: Logistic regression (last timestep features)")
    n_features = X_train.shape[2]
    linear = nn.Linear(n_features, 1, bias=True)
    optimizer = torch.optim.Adam(linear.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    # Train
    X_flat_train = X_train[:, -1, :]  # last timestep
    X_flat_val = X_val[:, -1, :]
    X_flat_test = X_test[:, -1, :]

    for epoch in range(200):
        # Mini-batch
        indices = torch.randperm(len(X_flat_train))
        for start in range(0, len(indices), 256):
            batch_idx = indices[start:start+256]
            x = X_flat_train[batch_idx]
            y = y_train[batch_idx]
            optimizer.zero_grad()
            loss = criterion(linear(x).squeeze(-1), y.squeeze(-1))
            loss.backward()
            optimizer.step()

    linear.eval()
    with torch.no_grad():
        val_acc_lr = ((linear(X_flat_val).squeeze(-1) > 0).float() == y_val.squeeze(-1)).float().mean().item()
        test_acc_lr = ((linear(X_flat_test).squeeze(-1) > 0).float() == y_test.squeeze(-1)).float().mean().item()
        train_acc_lr = ((linear(X_flat_train).squeeze(-1) > 0).float() == y_train.squeeze(-1)).float().mean().item()

    print(f"  train={train_acc_lr:.1%}  val={val_acc_lr:.1%}  test={test_acc_lr:.1%}")
    print(f"  weights: {linear.weight.data.squeeze().numpy()}")
    print(f"  bias: {linear.bias.data.item():.4f}")

    # --- Baseline 5: Linear model on full sequence (flattened) ---
    print(f"\nBASELINE: Logistic regression (full sequence flattened, {config.seq_len}x{n_features}={config.seq_len*n_features} features)")
    seq_features = config.seq_len * n_features
    linear_seq = nn.Linear(seq_features, 1, bias=True)
    optimizer = torch.optim.Adam(linear_seq.parameters(), lr=1e-3)

    X_seq_train = X_train.reshape(-1, seq_features)
    X_seq_val = X_val.reshape(-1, seq_features)
    X_seq_test = X_test.reshape(-1, seq_features)

    for epoch in range(200):
        indices = torch.randperm(len(X_seq_train))
        for start in range(0, len(indices), 256):
            batch_idx = indices[start:start+256]
            x = X_seq_train[batch_idx]
            y = y_train[batch_idx]
            optimizer.zero_grad()
            loss = criterion(linear_seq(x).squeeze(-1), y.squeeze(-1))
            loss.backward()
            optimizer.step()

    linear_seq.eval()
    with torch.no_grad():
        val_acc_seq = ((linear_seq(X_seq_val).squeeze(-1) > 0).float() == y_val.squeeze(-1)).float().mean().item()
        test_acc_seq = ((linear_seq(X_seq_test).squeeze(-1) > 0).float() == y_test.squeeze(-1)).float().mean().item()
        train_acc_seq = ((linear_seq(X_seq_train).squeeze(-1) > 0).float() == y_train.squeeze(-1)).float().mean().item()

    print(f"  train={train_acc_seq:.1%}  val={val_acc_seq:.1%}  test={test_acc_seq:.1%}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"  Random:              50.0%")
    print(f"  Majority class:      val={val_maj:.1%}  test={test_maj:.1%}")
    print(f"  Best single feature: val (see above)")
    print(f"  LogReg (last step):  val={val_acc_lr:.1%}  test={test_acc_lr:.1%}")
    print(f"  LogReg (full seq):   val={val_acc_seq:.1%}  test={test_acc_seq:.1%}")
    print(f"  RNN h16 (dense):     val=66.7%  test=67.0%")
    print(f"  RNN h16 (5 W_hh):   val=~64.4%  test=~65.0%")
