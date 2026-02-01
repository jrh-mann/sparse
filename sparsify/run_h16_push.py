"""
Push W_hh toward maximum sparsity.

Uses the tested MagnitudePruner (which handles flat indexing correctly)
with density-aware LR scaling so surviving weights can compensate.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from config import Config
from data import download_klines, prepare_data
from model import MicroRNN
from sparsifier import MagnitudePruner
from run import sparsify


class DensityAwareLR:
    """Scale LR by 1/density so the effective per-weight learning signal grows."""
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


def sparsify_with_lr(model, pruner, train_loader, val_loader, test_loader,
                     base_lr=1e-4, epochs=200, out_dir=None):
    """Sparsify with density-aware LR scheduling."""
    import csv
    import torch.nn as nn
    from plot_sparse import plot_sparsify_dashboard

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    lr_sched = DensityAwareLR(optimizer, base_lr, pruner, max_multiplier=10.0)

    from run import evaluate
    baseline = evaluate(model, val_loader, criterion, device)
    print(f"Baseline: val_loss={baseline['loss']:.4f}, val_acc={baseline['acc']:.1%}")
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
    last_plot_step = 0

    config_info = (f"push | target={pruner.target_sparsity:.0%} | "
                   f"params={pruner.n_total()} | base_lr={base_lr}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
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
        val_metrics = evaluate(model, val_loader, criterion, device)
        test_metrics = evaluate(model, test_loader, criterion, device)

        phase = "recovery" if pruner.should_stop_pruning() else "pruning"
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch, "step": global_step,
            "train_loss": train_loss, "val_loss": val_metrics["loss"],
            "test_loss": test_metrics["loss"],
            "train_acc": train_acc, "val_acc": val_metrics["acc"],
            "test_acc": test_metrics["acc"],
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
              f"loss t/v/te={train_loss:.4f}/{val_metrics['loss']:.4f}/{test_metrics['loss']:.4f} | "
              f"acc t/v/te={train_acc:.1%}/{val_metrics['acc']:.1%}/{test_metrics['acc']:.1%} | "
              f"W_hh={pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()}) | "
              f"lr={current_lr:.2e}")

        if global_step - last_plot_step >= 1000 or epoch == 1:
            plot_sparsify_dashboard(log_path, config_info=config_info)
            last_plot_step = global_step

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(model.state_dict(), out_dir / "model_sparse_best.pt")

    # Final
    torch.save(model.state_dict(), out_dir / "model_sparse_final.pt")
    torch.save(pruner.masks, out_dir / "masks.pt")
    plot_sparsify_dashboard(log_path, config_info=config_info)

    test_metrics = evaluate(model, test_loader, criterion, device)

    print(f"\n=== DONE ===")
    print(f"Baseline: {baseline['acc']:.1%}")
    print(f"Best val: {best_val_acc:.1%}")
    print(f"Test:     {test_metrics['acc']:.1%}")
    print(f"W_hh:     {pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()})")
    print(f"Overall:  {pruner.sparsity_overall():.1%} ({pruner.n_active_all()}/{pruner.n_total_all()})")


if __name__ == "__main__":
    CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_vol" / "vol_size_h16_L1" / "model_best.pt"

    config = Config(
        hidden_dim=16, n_layers=1, bias=False,
        features=["rv_5", "rv_10", "rv_30", "rv_60", "spread", "volume_norm", "abs_ret_1", "ret_1"],
        task="volatility", seq_len=10, batch_size=256,
    )

    model = MicroRNN(config)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    print(f"Loaded: {model.count_parameters()} params")

    df = download_klines()
    train_loader, val_loader, test_loader, balance = prepare_data(config, df=df)

    # With ~842 steps/epoch and prune_every=50, prune_count=1:
    # ~17 prunes/epoch, need 250 prunes for 98% of 256 → ~15 epochs pruning
    # Then 185 epochs of recovery
    pruner = MagnitudePruner(
        model,
        target_sparsity=0.98,
        prune_every=50,
        prune_count=1,
        target_layers=["weight_hh"],
    )

    sparsify_with_lr(
        model, pruner, train_loader, val_loader, test_loader,
        base_lr=1e-4, epochs=200,
        out_dir=Path("sparsify/runs/h16_L1_push_v2"),
    )
