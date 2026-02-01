"""
Slow sparsification to find max sparsity with minimal accuracy loss.

Prune 1 weight every 2000 steps (~5 prunes/epoch). No aggressive LR scaling.
Log everything so we can read the sparsity-accuracy tradeoff curve.
"""
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from model import MicroRNN
from data_trades import prepare_trade_data
from sparsifier import MagnitudePruner
from plot_sparse import plot_sparsify_dashboard

DATA_DIR = Path(__file__).parent.parent / "data" / "aggtrades"

FEATURES = ["sign", "signed_qty", "log_qty", "log_return", "log_dt",
            "vwap_dev", "flow_imbalance_20", "relative_size"]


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


if __name__ == "__main__":
    CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_trades" / "h16" / "model_best.pt"
    OUT_DIR = Path("sparsify/runs/trades_h16_slow")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = Config(hidden_dim=16, n_layers=1, bias=False,
                    features=FEATURES, seq_len=50)

    model = MicroRNN(config)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    print(f"Loaded: {model.count_parameters()} params")

    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=50, horizon=20, stride=5,
        batch_size=512, max_files=14,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Baseline
    criterion = nn.BCEWithLogitsLoss()
    baseline_val = evaluate(model, val_ld, criterion, device)
    baseline_test = evaluate(model, test_ld, criterion, device)
    print(f"Baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")

    # Slow pruner: 1 weight every 2000 steps
    # ~9600 steps/epoch → ~5 prunes/epoch → ~50 epochs to hit 98%
    pruner = MagnitudePruner(
        model,
        target_sparsity=1.0,  # no ceiling — let it go until we stop
        prune_every=2000,
        prune_count=1,
        target_layers=["weight_hh"],
    )

    print(f"Prunable layers: {pruner.prunable_layers()}")
    print(f"Prunable params: {pruner.n_total()}/{pruner.n_total_all()}")

    # Conservative LR — just the training LR, no scaling
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    log_path = OUT_DIR / "sparsify_log.csv"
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
    config_info = (f"slow prune | W_hh={pruner.n_total()} | "
                   f"baseline_val={baseline_val['acc']:.1%}")

    for epoch in range(1, 201):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for X, y in train_ld:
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

            global_step += 1
            train_loss_sum += loss.item() * len(y)
            preds = (logits > 0).float()
            train_correct += (preds == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val = evaluate(model, val_ld, criterion, device)
        test = evaluate(model, test_ld, criterion, device)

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

        sp_pct = pruner.sparsity() * 100
        n_active = pruner.n_active()
        acc_drop = baseline_val["acc"] - val["acc"]

        print(f"Epoch {epoch:03d} [{phase:8s}] | "
              f"acc t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} | "
              f"W_hh={sp_pct:.1f}% ({n_active}/256) | "
              f"Δval={acc_drop:+.2%}")

        plot_sparsify_dashboard(log_path, config_info=config_info)

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_sparse_best.pt")

        # Save checkpoint at each new sparsity level
        torch.save(model.state_dict(), OUT_DIR / f"model_active_{n_active}.pt")

    torch.save(model.state_dict(), OUT_DIR / "model_sparse_final.pt")
    torch.save(pruner.masks, OUT_DIR / "masks.pt")

    test = evaluate(model, test_ld, criterion, device)
    print(f"\n=== DONE ===")
    print(f"Baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")
    print(f"Best val: {best_val_acc:.2%}")
    print(f"Final test: {test['acc']:.2%}")
    print(f"W_hh: {pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()})")
