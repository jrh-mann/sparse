"""Resume slow sparsification from last checkpoint."""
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
OUT_DIR = Path("sparsify/runs/trades_h16_slow")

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
    # Resume from last saved checkpoint
    RESUME_ACTIVE = 117  # last epoch in log had 117 active
    RESUME_EPOCH = 29
    RESUME_STEP = 279241

    # But we only have model_active_122.pt saved (epoch 28)
    # Use the model from the log's last fully completed epoch
    # Actually let's use model_active_122.pt and set pruner to match
    CHECKPOINT = OUT_DIR / "model_active_122.pt"

    config = Config(hidden_dim=16, n_layers=1, bias=False,
                    features=FEATURES, seq_len=50)

    model = MicroRNN(config)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    print(f"Loaded checkpoint: 122 active W_hh")

    train_ld, val_ld, test_ld, balance = prepare_trade_data(
        DATA_DIR, features=FEATURES,
        seq_len=50, horizon=20, stride=5,
        batch_size=512, max_files=14,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()

    # Get true baseline from the dense model
    dense_model = MicroRNN(config)
    dense_model.load_state_dict(torch.load(
        Path(__file__).parent.parent / "training" / "runs_trades" / "h16" / "model_best.pt",
        weights_only=True))
    dense_model = dense_model.to(device)
    baseline_val = evaluate(dense_model, val_ld, criterion, device)
    baseline_test = evaluate(dense_model, test_ld, criterion, device)
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")
    del dense_model

    # Current checkpoint accuracy
    current = evaluate(model, val_ld, criterion, device)
    print(f"Resumed at: val={current['acc']:.2%}")

    # Create pruner and initialize masks from the checkpoint's zero pattern
    pruner = MagnitudePruner(
        model,
        target_sparsity=1.0,
        prune_every=2000,
        prune_count=1,
        target_layers=["weight_hh"],
    )

    # Rebuild masks from the actual zeros in the checkpoint
    with torch.no_grad():
        for name, mask in pruner.masks.items():
            param = dict(model.named_parameters())[name]
            new_mask = (param.abs() > 1e-10).float()
            mask.copy_(new_mask)
    pruner.apply_masks()

    n_active = pruner.n_active()
    print(f"Recovered masks: {n_active}/256 active ({pruner.sparsity():.1%} sparse)")

    # Set pruner step count to match where we left off
    # 28 epochs * 9629 steps = ~269,612 steps, prune_every=2000 → ~134 prunes done
    pruner._step_count = RESUME_STEP

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    # Read existing log to get field names and append
    log_path = OUT_DIR / "sparsify_log.csv"
    layer_names = list(pruner.masks.keys())
    fieldnames = [
        "epoch", "step", "train_loss", "val_loss", "test_loss",
        "train_acc", "val_acc", "test_acc",
        "sparsity", "sparsity_overall", "n_active", "n_total",
        "n_active_all", "n_total_all", "phase", "lr",
    ] + [f"sparsity_{n}" for n in layer_names]

    config_info = (f"slow prune | W_hh={pruner.n_total()} | "
                   f"baseline_val={baseline_val['acc']:.1%}")

    global_step = RESUME_STEP
    best_val_acc = 0.0

    for epoch in range(RESUME_EPOCH + 1, 201):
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

        n_active = pruner.n_active()
        acc_drop = baseline_val["acc"] - val["acc"]

        print(f"Epoch {epoch:03d} [{phase:8s}] | "
              f"acc t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} | "
              f"W_hh={pruner.sparsity()*100:.1f}% ({n_active}/256) | "
              f"Δval={acc_drop:+.2%}")

        plot_sparsify_dashboard(log_path, config_info=config_info)

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_sparse_best.pt")

        torch.save(model.state_dict(), OUT_DIR / f"model_active_{n_active}.pt")

        # Early stop if we've hit 0 active or accuracy collapsed
        if n_active == 0:
            print("All weights pruned, stopping.")
            break

    torch.save(model.state_dict(), OUT_DIR / "model_sparse_final.pt")
    torch.save(pruner.masks, OUT_DIR / "masks.pt")

    test = evaluate(model, test_ld, criterion, device)
    print(f"\n=== DONE ===")
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")
    print(f"Best sparse val: {best_val_acc:.2%}")
    print(f"Final test: {test['acc']:.2%}")
    print(f"W_hh: {pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()})")
