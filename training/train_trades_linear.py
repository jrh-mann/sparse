"""Train flat linear baseline on same 14-day trade data for fair comparison."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from data_trades import prepare_trade_data

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"
OUT_DIR = Path(__file__).parent / "runs_trades" / "flat_linear"

FEATURES = ["sign", "signed_qty", "log_qty", "log_return", "log_dt",
            "vwap_dev", "flow_imbalance_20", "relative_size"]
SEQ_LEN = 50


class FlatLinear(nn.Module):
    """Logistic regression on the full flattened sequence."""
    def __init__(self, seq_len, n_features):
        super().__init__()
        self.linear = nn.Linear(seq_len * n_features, 1)

    def forward(self, x):
        return self.linear(x.reshape(x.size(0), -1)).squeeze(-1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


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


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=SEQ_LEN, horizon=20, stride=5,
        batch_size=512, max_files=14,
    )

    model = FlatLinear(SEQ_LEN, len(FEATURES))
    device = "cpu"
    model = model.to(device)
    print(f"Model: {model.count_parameters()} params")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    best_val_acc = 0
    for epoch in range(1, 31):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for X, y in train_ld:
            X, y = X.to(device), y.squeeze(-1).to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += loss.item() * len(y)
            train_correct += ((logits > 0).float() == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        val = evaluate(model, val_ld, device)

        print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f} train_acc={train_acc:.1%} "
              f"val_loss={val['loss']:.4f} val_acc={val['acc']:.1%}")

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_best.pt")
            print(f"  -> New best val acc: {best_val_acc:.1%}")

    model.load_state_dict(torch.load(OUT_DIR / "model_best.pt", weights_only=True))
    test = evaluate(model, test_ld, device)
    val = evaluate(model, val_ld, device)
    print(f"\nFinal: val={val['acc']:.1%} test={test['acc']:.1%}")
    print(f"Params: {model.count_parameters()}")
