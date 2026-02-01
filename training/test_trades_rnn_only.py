"""Run just the RNN models to compare against collected linear baselines."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from model import MicroRNN
from data_trades import prepare_trade_data

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"
FEATURES = ["sign", "signed_qty", "log_qty", "log_return", "log_dt",
            "vwap_dev", "flow_imbalance_20", "relative_size"]


def evaluate(model, loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.squeeze(-1).to(device)
            logits = model(X)
            loss_sum += criterion(logits, y).item() * len(y)
            preds = (logits > 0).float()
            correct += (preds == y).sum().item()
            total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total}


def train_rnn(model, train_ld, val_ld, test_ld, epochs=30, lr=1e-3, label=""):
    device = "cpu"
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_ld:
            X, y = X.to(device), y.squeeze(-1).to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val = evaluate(model, val_ld, device)
        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            train = evaluate(model, train_ld, device)
            print(f"  [{label}] Epoch {epoch:02d}: "
                  f"train={train['acc']:.1%} val={val['acc']:.1%}")

    model.load_state_dict(best_state)
    train = evaluate(model, train_ld, device)
    val = evaluate(model, val_ld, device)
    test = evaluate(model, test_ld, device)
    return train["acc"], val["acc"], test["acc"]


if __name__ == "__main__":
    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=50, horizon=20, stride=5,
        batch_size=512, max_files=7,
    )

    for h in [8, 16, 32]:
        print(f"\n--- RNN h={h} ---")
        config = Config(hidden_dim=h, n_layers=1, bias=False,
                        features=FEATURES, seq_len=50)
        model = MicroRNN(config)
        print(f"  Params: {model.count_parameters()}")
        tr, va, te = train_rnn(model, train_ld, val_ld, test_ld,
                               epochs=30, lr=1e-3, label=f"rnn-h{h}")
        print(f"  FINAL: train={tr:.1%} val={va:.1%} test={te:.1%}")

    print(f"\n{'='*60}")
    print("Linear baselines (from previous run):")
    print("  Majority:     val=54.1%  test=58.7%")
    print("  Last-step:    val=75.5%  test=78.3%")
    print("  Mean-pool:    val=74.3%  test=77.3%")
    print("  Flat linear:  val=76.5%  test=78.9%")
