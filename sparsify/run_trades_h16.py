"""
Sparsify h=16 RNN trained on trade flow data.

Push W_hh toward high sparsity with density-aware LR.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from config import Config
from model import MicroRNN
from data_trades import prepare_trade_data
from sparsifier import MagnitudePruner

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"


class DensityAwareLR:
    """Scale LR by 1/density so surviving weights can compensate."""
    def __init__(self, optimizer, base_lr, sparsifier, max_multiplier=10.0):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.sparsifier = sparsifier
        self.max_multiplier = max_multiplier

    def step(self):
        density = max(1 - self.sparsifier.sparsity(), 0.01)
        multiplier = min(1.0 / density, self.max_multiplier)
        new_lr = self.base_lr * multiplier
        for pg in self.optimizer.param_groups:
            pg["lr"] = new_lr


def evaluate(model, loader, criterion, device):
    model.eval()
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


def sparsify_trades(model, pruner, train_loader, val_loader, test_loader,
                    base_lr=5e-4, epochs=100, out_dir=None):
    """Sparsify with density-aware LR, logging train/val/test per epoch."""
    import csv
    sys.path.insert(0, str(Path(__file__).parent))
    from plot_sparse import plot_sparsify_dashboard

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    lr_sched = DensityAwareLR(optimizer, base_lr, pruner, max_multiplier=10.0)

    baseline = evaluate(model, val_loader, criterion, device)
    baseline_test = evaluate(model, test_loader, criterion, device)
    print(f"Baseline: val={baseline['acc']:.1%} test={baseline_test['acc']:.1%}")
    print(f"Prunable layers: {pruner.prunable_layers()}")
    print(f"Prunable params: {pruner.n_total()}/{pruner.n_total_all()}")

    log_path = out_dir / "sparsify_log.csv"
    layer_names = list(pruner.masks.keys())
    fieldnames = [
        "epoch", "step", "train_loss", "val_loss", "test_loss",
        "train_acc", "val_acc", "test_acc",
        "sparsity", "sparsity_overall", "n_active", "n_total",
        "n_active_all", "n_total_all", "phase", "lr",
    ] + [f"sparsity_{n}" for n in layer_names]

    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    global_step = 0
    best_val_acc = 0.0

    config_info = (f"trades h16 | target={pruner.target_sparsity:.0%} | "
                   f"W_hh={pruner.n_total()} | base_lr={base_lr}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for X, y in train_loader:
            X, y = X.to(device), y.squeeze(-1).to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()

            pruner.apply_mask_to_grads()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            pruner.apply_masks()
            pruner.step()
            pruner.apply_masks()
            lr_sched.step()

            global_step += 1
            train_loss_sum += loss.item() * len(y)
            preds = (logits > 0).float()
            train_correct += (preds == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val = evaluate(model, val_loader, criterion, device)
        test = evaluate(model, test_loader, criterion, device)

        phase = "recovery" if pruner.should_stop_pruning() else "pruning"
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch, "step": global_step,
            "train_loss": train_loss, "val_loss": val["loss"],
            "test_loss": test["loss"],
            "train_acc": train_acc, "val_acc": val["acc"],
            "test_acc": test["acc"],
            "sparsity": pruner.sparsity(),
            "sparsity_overall": pruner.sparsity_overall(),
            "n_active": pruner.n_active(), "n_total": pruner.n_total(),
            "n_active_all": pruner.n_active_all(),
            "n_total_all": pruner.n_total_all(),
            "phase": phase, "lr": current_lr,
        }
        layer_sp = pruner.sparsity_per_layer()
        for n in layer_names:
            row[f"sparsity_{n}"] = layer_sp.get(n, 0.0)

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(f"Epoch {epoch:03d} [{phase:8s}] | "
              f"loss t/v/te={train_loss:.4f}/{val['loss']:.4f}/{test['loss']:.4f} | "
              f"acc t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} | "
              f"W_hh={pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()}) | "
              f"lr={current_lr:.2e}")

        plot_sparsify_dashboard(log_path, config_info=config_info)

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), out_dir / "model_sparse_best.pt")

    torch.save(model.state_dict(), out_dir / "model_sparse_final.pt")
    torch.save(pruner.masks, out_dir / "masks.pt")
    plot_sparsify_dashboard(log_path, config_info=config_info)

    test = evaluate(model, test_loader, criterion, device)
    print(f"\n=== DONE ===")
    print(f"Baseline: val={baseline['acc']:.1%} test={baseline_test['acc']:.1%}")
    print(f"Best val: {best_val_acc:.1%}")
    print(f"Final test: {test['acc']:.1%}")
    print(f"W_hh: {pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()})")
    print(f"Overall: {pruner.sparsity_overall():.1%} ({pruner.n_active_all()}/{pruner.n_total_all()})")


if __name__ == "__main__":
    CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_trades" / "h16" / "model_best.pt"

    FEATURES = ["sign", "signed_qty", "log_qty", "log_return", "log_dt",
                "vwap_dev", "flow_imbalance_20", "relative_size"]

    config = Config(
        hidden_dim=16, n_layers=1, bias=False,
        features=FEATURES, seq_len=50,
    )

    model = MicroRNN(config)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    print(f"Loaded: {model.count_parameters()} params")

    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=50, horizon=20, stride=5,
        batch_size=512, max_files=14,
    )

    # With ~9,628 steps/epoch (4.9M samples / 512 batch) and prune_every=200:
    # ~48 prunes/epoch, need 250 prunes for 98% of 256 → ~5 epochs pruning
    # Then 95 epochs recovery
    pruner = MagnitudePruner(
        model,
        target_sparsity=0.98,
        prune_every=200,
        prune_count=1,
        target_layers=["weight_hh"],
    )

    sparsify_trades(
        model, pruner, train_ld, val_ld, test_ld,
        base_lr=5e-4, epochs=100,
        out_dir=Path("sparsify/runs/trades_h16_push"),
    )
