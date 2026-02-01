"""Train RNN on FI-2010 LOB mid-price prediction."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from data_fi2010 import prepare_fi2010

DATA_DIR = Path(__file__).parent.parent / "data" / "fi2010"


class MicroRNN_MC(nn.Module):
    """MicroRNN for multi-class classification."""
    def __init__(self, config, n_classes=3):
        super().__init__()
        self.config = config
        self.rnn = nn.RNN(
            input_size=config.n_features,
            hidden_size=config.hidden_dim,
            num_layers=config.n_layers,
            bias=config.bias,
            batch_first=True,
            nonlinearity="relu",
        )
        self.output = nn.Linear(config.hidden_dim, n_classes, bias=config.bias)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.output(out[:, -1, :])

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss_sum += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--n_features", type=int, default=40)
    args = parser.parse_args()

    OUT_DIR = Path(__file__).parent / "runs_fi2010" / f"h{args.hidden}_k{args.horizon}_T{args.T}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=args.horizon, T=args.T,
        batch_size=args.batch, n_features=args.n_features,
    )

    config = Config(
        hidden_dim=args.hidden, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(args.n_features)],
        seq_len=args.T,
    )

    model = MicroRNN_MC(config, n_classes=3)
    device = "cpu"
    model = model.to(device)
    print(f"Model: {model.count_parameters()} params "
          f"(W_ih={args.n_features * args.hidden}, W_hh={args.hidden**2}, "
          f"W_out={args.hidden * 3})")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_acc = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for X, y in train_ld:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        val = evaluate(model, val_ld, criterion, device)

        print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f} train_acc={train_acc:.1%} "
              f"val_loss={val['loss']:.4f} val_acc={val['acc']:.1%}")

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_best.pt")
            print(f"  -> New best val acc: {best_val_acc:.1%}")

    # Final eval
    model.load_state_dict(torch.load(OUT_DIR / "model_best.pt", weights_only=True))
    test = evaluate(model, test_ld, criterion, device)
    val = evaluate(model, val_ld, criterion, device)
    print(f"\nFinal: val={val['acc']:.1%} test={test['acc']:.1%}")
    config.save(OUT_DIR / "config.json")
