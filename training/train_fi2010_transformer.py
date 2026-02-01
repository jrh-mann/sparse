"""Train a minimal Transformer on FI-2010 LOB mid-price prediction."""
import sys
import csv
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from data_fi2010 import prepare_fi2010

DATA_DIR = Path(__file__).parent.parent / "data" / "fi2010"


class MicroTransformer(nn.Module):
    """1-layer, 1-head Transformer for 3-class mid-price prediction."""

    def __init__(self, n_features=40, d_model=32, nhead=1, dim_feedforward=128,
                 seq_len=100, n_classes=3, bias=False):
        super().__init__()
        self.d_model = d_model

        # Input projection: map 40 LOB features -> d_model
        self.input_proj = nn.Linear(n_features, d_model, bias=bias)

        # Learnable positional encoding
        self.pos_enc = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)

        # Single transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            batch_first=True,
            bias=bias,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Output head: last timestep -> 3 classes
        self.output = nn.Linear(d_model, n_classes, bias=bias)

    def forward(self, x):
        # x: [batch, seq_len, n_features]
        x = self.input_proj(x)          # [batch, seq_len, d_model]
        x = x + self.pos_enc            # add positional encoding
        x = self.transformer(x)         # [batch, seq_len, d_model]
        return self.output(x[:, -1, :]) # last timestep -> [batch, n_classes]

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


def plot_dashboard(log_path, out_path, n_params, total_epochs):
    """Read CSV log and regenerate dashboard.png."""
    rows = []
    with open(log_path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    if not rows:
        return

    epochs = [r["epoch"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'MicroTransformer (1L/1H, d=32, {n_params:,} params) — epoch {int(epochs[-1])}/{total_epochs}',
                 fontsize=13, fontweight='bold')

    ax1.plot(epochs, [r["train_acc"] for r in rows], label="Train", color="#3498db", linewidth=1.5)
    ax1.plot(epochs, [r["val_acc"] for r in rows], label="Val", color="#e74c3c", linewidth=1.5)
    ax1.plot(epochs, [r["test_acc"] for r in rows], label="Test", color="#2ecc71", linewidth=1.5)
    ax1.axhline(0.5485, color="#e74c3c", linestyle="--", alpha=0.4, label="RNN val (54.9%)")
    ax1.axhline(0.5537, color="#2ecc71", linestyle="--", alpha=0.4, label="RNN test (55.4%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.set_ylim(0.3, 0.8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [r["train_loss"] for r in rows], label="Train", color="#3498db", linewidth=1.5)
    ax2.plot(epochs, [r["val_loss"] for r in rows], label="Val", color="#e74c3c", linewidth=1.5)
    ax2.plot(epochs, [r["test_loss"] for r in rows], label="Test", color="#2ecc71", linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Loss")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--nhead", type=int, default=1)
    parser.add_argument("--dim_ff", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--n_features", type=int, default=40)
    parser.add_argument("--print_every", type=int, default=10)
    parser.add_argument("--plot_every", type=int, default=5)
    args = parser.parse_args()

    OUT_DIR = Path(__file__).parent / "runs_fi2010_transformer" / f"d{args.d_model}_k{args.horizon}_T{args.T}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=args.horizon, T=args.T,
        batch_size=args.batch, n_features=args.n_features,
    )

    model = MicroTransformer(
        n_features=args.n_features,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_ff,
        seq_len=args.T,
        n_classes=3,
        bias=False,
    )
    device = "cpu"
    model = model.to(device)

    n_params = model.count_parameters()
    print(f"MicroTransformer: {n_params:,} params")
    print(f"  d_model={args.d_model}, nhead={args.nhead}, dim_ff={args.dim_ff}")
    print(f"  (RNN baseline: 2,400 params)")
    print()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    log_path = OUT_DIR / "train_log.csv"
    dash_path = OUT_DIR / "dashboard.png"
    log_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "test_loss", "test_acc"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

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
        test = evaluate(model, test_ld, criterion, device)

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow({
                "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val["loss"], "val_acc": val["acc"],
                "test_loss": test["loss"], "test_acc": test["acc"],
            })

        if epoch % args.print_every == 0 or epoch == 1:
            print(f"E{epoch:03d}/{args.epochs}: "
                  f"t={train_acc:.1%} v={val['acc']:.1%} te={test['acc']:.1%} "
                  f"tl={train_loss:.3f} vl={val['loss']:.3f}")

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_best.pt")

        if epoch % args.plot_every == 0:
            plot_dashboard(log_path, dash_path, n_params, args.epochs)

    # Final plot + eval
    plot_dashboard(log_path, dash_path, n_params, args.epochs)

    model.load_state_dict(torch.load(OUT_DIR / "model_best.pt", weights_only=True))
    test = evaluate(model, test_ld, criterion, device)
    val = evaluate(model, val_ld, criterion, device)
    print(f"\n{'='*60}")
    print(f"Final results (best model by val acc):")
    print(f"  Val:  {val['acc']:.1%} (loss={val['loss']:.4f})")
    print(f"  Test: {test['acc']:.1%} (loss={test['loss']:.4f})")
    print(f"  Params: {n_params:,}")
    print(f"{'='*60}")

    config = Config(
        hidden_dim=args.d_model, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(args.n_features)],
        seq_len=args.T,
    )
    config.save(OUT_DIR / "config.json")
