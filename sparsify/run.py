"""
Sparsification training loop.

Takes a pretrained model, data loaders, and a Sparsifier.
Continues training while the sparsifier prunes weights on its schedule.
Logs loss, accuracy, and sparsity at each epoch.
"""
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
from config import Config
from model import MicroRNN

from sparsifier import Sparsifier
from plot_sparse import plot_sparsify_dashboard


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> dict:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += criterion(logits, y).item() * len(y)
            preds = (logits > 0).float()
            correct += (preds == y).sum().item()
            total += len(y)
    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }


def sparsify(
    model: nn.Module,
    sparsifier: Sparsifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader = None,
    lr: float = 1e-4,
    epochs: int = 100,
    grad_clip: float = 1.0,
    plot_every_steps: int = 1000,
    out_dir: Path = Path("sparsify_runs/default"),
    device: torch.device = None,
) -> dict:
    """
    Run sparsification: continue training with pruning on the sparsifier's schedule.

    Returns dict with final metrics and path to artifacts.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Evaluate baseline (pre-sparsification)
    baseline = evaluate(model, val_loader, criterion, device)
    print(f"Baseline: val_loss={baseline['loss']:.4f}, val_acc={baseline['acc']:.1%}")
    print(f"Prunable layers: {sparsifier.prunable_layers()}")
    print(f"Prunable params: {sparsifier.n_total()}/{sparsifier.n_total_all()} "
          f"({sparsifier.n_total()/sparsifier.n_total_all():.0%})")

    # CSV log
    log_path = out_dir / "sparsify_log.csv"
    fieldnames = [
        "epoch", "step", "train_loss", "val_loss", "train_acc", "val_acc",
        "sparsity", "sparsity_overall", "n_active", "n_total",
        "n_active_all", "n_total_all", "phase",
    ]
    # Add per-layer sparsity columns
    layer_names = list(sparsifier.masks.keys())
    fieldnames += [f"sparsity_{n}" for n in layer_names]

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    global_step = 0
    best_val_acc = 0.0
    pruning_finished_epoch = None
    last_plot_step = 0

    config_info = (f"target={sparsifier.target_sparsity:.0%} | "
                   f"params={sparsifier.n_total()} | lr={lr}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()

            # Mask gradients so pruned weights stay at zero
            sparsifier.apply_mask_to_grads()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            # Re-apply masks after optimizer step
            sparsifier.apply_masks()
            # Let sparsifier decide if it's time to prune
            sparsifier.step()
            # Apply masks again after potential pruning
            sparsifier.apply_masks()

            global_step += 1
            train_loss_sum += loss.item() * len(y)
            preds = (logits > 0).float()
            train_correct += (preds == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)

        # Phase tracking
        if sparsifier.should_stop_pruning():
            phase = "recovery"
            if pruning_finished_epoch is None:
                pruning_finished_epoch = epoch
                print(f"\n--- Pruning complete at epoch {epoch}, "
                      f"sparsity={sparsifier.sparsity():.1%} ---")
                print(f"--- Entering recovery phase ---\n")
        else:
            phase = "pruning"

        current_sparsity = sparsifier.sparsity()
        overall_sparsity = sparsifier.sparsity_overall()
        layer_sparsity = sparsifier.sparsity_per_layer()

        # Log
        row = {
            "epoch": epoch,
            "step": global_step,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "train_acc": train_acc,
            "val_acc": val_metrics["acc"],
            "sparsity": current_sparsity,
            "sparsity_overall": overall_sparsity,
            "n_active": sparsifier.n_active(),
            "n_total": sparsifier.n_total(),
            "n_active_all": sparsifier.n_active_all(),
            "n_total_all": sparsifier.n_total_all(),
            "phase": phase,
        }
        for n in layer_names:
            row[f"sparsity_{n}"] = layer_sparsity.get(n, 0.0)

        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        # Console
        print(f"Epoch {epoch:03d} [{phase:8s}] | "
              f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
              f"train_acc={train_acc:.1%} val_acc={val_metrics['acc']:.1%} | "
              f"prunable={current_sparsity:.1%} ({sparsifier.n_active()}/{sparsifier.n_total()}) "
              f"overall={overall_sparsity:.1%}")

        # Live dashboard
        if global_step - last_plot_step >= plot_every_steps or epoch == 1:
            plot_sparsify_dashboard(log_path, config_info=config_info)
            last_plot_step = global_step

        # Checkpoint best
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(model.state_dict(), out_dir / "model_sparse_best.pt")

    # Final test
    torch.save(model.state_dict(), out_dir / "model_sparse_final.pt")

    test_metrics = {"loss": None, "acc": None}
    if test_loader is not None:
        model.load_state_dict(torch.load(out_dir / "model_sparse_best.pt", weights_only=True))
        sparsifier.apply_masks()
        test_metrics = evaluate(model, test_loader, criterion, device)

    # Save masks
    torch.save(sparsifier.masks, out_dir / "masks.pt")

    # Final dashboard
    plot_sparsify_dashboard(log_path, config_info=config_info)

    results = {
        "baseline_val_acc": baseline["acc"],
        "best_val_acc": best_val_acc,
        "test_acc": test_metrics["acc"],
        "final_sparsity": sparsifier.sparsity(),
        "n_active": sparsifier.n_active(),
        "n_total": sparsifier.n_total(),
        "pruning_finished_epoch": pruning_finished_epoch,
        "out_dir": str(out_dir),
    }

    print(f"\n=== SPARSIFICATION COMPLETE ===")
    print(f"Baseline val acc:  {baseline['acc']:.1%}")
    print(f"Best val acc:      {best_val_acc:.1%}")
    if test_metrics["acc"] is not None:
        print(f"Test acc:          {test_metrics['acc']:.1%}")
    print(f"Sparsity:          {sparsifier.sparsity():.1%} "
          f"({sparsifier.n_active()}/{sparsifier.n_total()} active)")
    print(f"Artifacts:         {out_dir}/")

    return results
