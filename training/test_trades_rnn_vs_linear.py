"""
Compare RNN vs linear baselines on trade flow prediction.
This is the key test: does the RNN actually learn temporal structure?
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from model import MicroRNN
from data_trades import prepare_trade_data

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"

# Feature sets to test
FEATURES = ["sign", "signed_qty", "log_qty", "log_return", "log_dt",
            "vwap_dev", "flow_imbalance_20", "relative_size"]

SEQ_LEN = 50
HORIZON = 20
STRIDE = 5  # more overlap = more data
BATCH_SIZE = 512
N_FILES = 7  # ~1 week


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            target = y.squeeze(-1) if logits.dim() < y.dim() else y
            loss = criterion(logits, target)
            loss_sum += loss.item() * len(y)
            preds = (logits > 0).float()
            correct += (preds == target).sum().item()
            total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total}


def train_model(model, train_loader, val_loader, test_loader,
                epochs=30, lr=1e-3, device="cpu", label=""):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model = model.to(device)

    best_val_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            if out.dim() != y.dim():
                y = y.squeeze(-1) if out.dim() < y.dim() else y.unsqueeze(-1)
            loss = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val = evaluate(model, val_loader, criterion, device)
        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            train = evaluate(model, train_loader, criterion, device)
            print(f"  [{label}] Epoch {epoch:02d}: "
                  f"train={train['acc']:.1%} val={val['acc']:.1%}")

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, criterion, device)
    val = evaluate(model, val_loader, criterion, device)
    train = evaluate(model, train_loader, criterion, device)
    return {"train": train["acc"], "val": val["acc"], "test": test["acc"]}


class LastStepLinear(nn.Module):
    """Logistic regression on just the last timestep features."""
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.linear(x[:, -1, :])


class FlatLinear(nn.Module):
    """Logistic regression on the full flattened sequence."""
    def __init__(self, seq_len, n_features):
        super().__init__()
        self.linear = nn.Linear(seq_len * n_features, 1)

    def forward(self, x):
        return self.linear(x.reshape(x.size(0), -1))


class MeanPoolLinear(nn.Module):
    """Logistic regression on mean-pooled features (bag of trades)."""
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.linear(x.mean(dim=1))


if __name__ == "__main__":
    print(f"Features: {FEATURES}")
    print(f"seq_len={SEQ_LEN}, horizon={HORIZON}, stride={STRIDE}")

    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=SEQ_LEN, horizon=HORIZON, stride=STRIDE,
        batch_size=BATCH_SIZE, max_files=N_FILES,
    )

    device = "cpu"
    n_features = len(FEATURES)
    results = {}

    # --- Majority class ---
    X_batch, y_batch = next(iter(val_ld))
    # compute from all val
    all_y = torch.cat([y for _, y in val_ld])
    maj_val = max(all_y.mean().item(), 1 - all_y.mean().item())
    all_y_test = torch.cat([y for _, y in test_ld])
    maj_test = max(all_y_test.mean().item(), 1 - all_y_test.mean().item())
    print(f"\nMajority class: val={maj_val:.1%} test={maj_test:.1%}")
    results["majority"] = {"val": maj_val, "test": maj_test}

    # --- Last-step linear ---
    print("\n--- Last-step Linear ---")
    model = LastStepLinear(n_features)
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="last-step")
    results["last_step"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- Mean-pool linear ---
    print("\n--- Mean-pool Linear (bag of trades) ---")
    model = MeanPoolLinear(n_features)
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="mean-pool")
    results["mean_pool"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- Flat linear ---
    print("\n--- Flat Linear (all timesteps) ---")
    model = FlatLinear(SEQ_LEN, n_features)
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="flat")
    results["flat_linear"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- RNN h=8 ---
    print("\n--- RNN h=8 ---")
    config = Config(hidden_dim=8, n_layers=1, bias=False,
                    features=FEATURES, seq_len=SEQ_LEN)
    model = MicroRNN(config)
    print(f"  Params: {model.count_parameters()}")
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="rnn-h8")
    results["rnn_h8"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- RNN h=16 ---
    print("\n--- RNN h=16 ---")
    config = Config(hidden_dim=16, n_layers=1, bias=False,
                    features=FEATURES, seq_len=SEQ_LEN)
    model = MicroRNN(config)
    print(f"  Params: {model.count_parameters()}")
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="rnn-h16")
    results["rnn_h16"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- RNN h=32 ---
    print("\n--- RNN h=32 ---")
    config = Config(hidden_dim=32, n_layers=1, bias=False,
                    features=FEATURES, seq_len=SEQ_LEN)
    model = MicroRNN(config)
    print(f"  Params: {model.count_parameters()}")
    r = train_model(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label="rnn-h32")
    results["rnn_h32"] = r
    print(f"  FINAL: train={r['train']:.1%} val={r['val']:.1%} test={r['test']:.1%}")

    # --- Summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'Model':<25s} {'Train':>8s} {'Val':>8s} {'Test':>8s}")
    print(f"{'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    for name, r in results.items():
        t = f"{r.get('train', 0):.1%}" if 'train' in r else "  -  "
        v = f"{r['val']:.1%}"
        te = f"{r['test']:.1%}"
        print(f"{name:<25s} {t:>8s} {v:>8s} {te:>8s}")
