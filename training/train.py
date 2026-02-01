import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from model import MicroRNN
from plot import plot_dashboard


def evaluate(model: MicroRNN, loader: DataLoader, criterion: nn.Module,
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
        "n": total,
    }


def train(config: Config, train_loader: DataLoader = None,
          val_loader: DataLoader = None, test_loader: DataLoader = None,
          balance: dict = None) -> dict:
    """
    Run a full training loop.
    If loaders are not provided, calls data.prepare_data(config).
    Returns a results dict with final metrics.
    """
    # Setup
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    config.save()

    # Data
    if train_loader is None:
        from data import prepare_data
        train_loader, val_loader, test_loader, balance = prepare_data(config)

    # Model
    model = MicroRNN(config).to(device)
    n_params = model.count_parameters()
    print(f"Model: {n_params} parameters, hidden_dim={config.hidden_dim}, "
          f"n_layers={config.n_layers}, bias={config.bias}")

    # Loss
    pos_weight = None
    if balance and balance["pos_weight"] > 1.1:
        pos_weight = torch.tensor([balance["pos_weight"]], device=device)
        print(f"Using pos_weight={balance['pos_weight']:.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    # CSV log
    log_path = run_dir / "training_log.csv"
    norm_keys = [name for name, _ in model.named_parameters()]
    fieldnames = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"] + \
                 [f"norm_{k}" for k in norm_keys]

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    # Training loop
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    config_info = (f"h={config.hidden_dim} | L={config.n_layers} | "
                   f"bias={config.bias} | params={n_params} | "
                   f"feat={config.n_features} | seq={config.seq_len}")

    for epoch in range(1, config.epochs + 1):
        # Train
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            train_loss_sum += loss.item() * len(y)
            preds = (logits > 0).float()
            train_correct += (preds == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["acc"]

        # Weight norms
        norms = model.weight_norms()

        # Current LR
        current_lr = optimizer.param_groups[0]["lr"]

        # Log to CSV
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "lr": current_lr,
        }
        for k in norm_keys:
            row[f"norm_{k}"] = norms[k]

        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        # Console
        print(f"Epoch {epoch:03d} | "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
              f"train_acc={train_acc:.1%} val_acc={val_acc:.1%} | "
              f"lr={current_lr:.2e}")

        # Dashboard
        if epoch % config.plot_every == 0:
            plot_dashboard(log_path, config_info=config_info)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), run_dir / "model_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping at epoch {epoch} (patience={config.patience})")
                break

    # Test evaluation
    test_metrics = {"loss": None, "acc": None, "n": 0}
    if test_loader is not None:
        # Load best model for test
        model.load_state_dict(torch.load(run_dir / "model_best.pt", weights_only=True))
        test_metrics = evaluate(model, test_loader, criterion, device)

    # Final dashboard
    plot_dashboard(log_path, config_info=config_info)

    # Summary
    results = {
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "n_params": n_params,
        "epochs_trained": epoch,
        "run_dir": str(run_dir),
    }

    print(f"\n=== TRAINING COMPLETE ===")
    print(f"Best val accuracy: {best_val_acc:.1%} @ epoch {best_epoch}")
    if test_metrics["acc"] is not None:
        print(f"Test accuracy: {test_metrics['acc']:.1%}")
    print(f"Parameters: {n_params}")
    print(f"Artifacts: {run_dir}/")

    return results


if __name__ == "__main__":
    config = Config()
    train(config)
