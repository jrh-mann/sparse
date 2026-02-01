"""Sparsify h=32 RNN trained on FI-2010 LOB data."""
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from data_fi2010 import prepare_fi2010
from sparsifier import MagnitudePruner
from plot_sparse import plot_sparsify_dashboard

# Reuse model class from training
from train_fi2010 import MicroRNN_MC, evaluate

DATA_DIR = Path(__file__).parent.parent / "data" / "fi2010"
CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_fi2010" / "h32_k100_T100" / "model_best.pt"
OUT_DIR = Path("sparsify/runs/fi2010_h32")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = Config(hidden_dim=32, n_layers=1, bias=False,
                    features=[f"lob_{i}" for i in range(40)], seq_len=100)

    model = MicroRNN_MC(config, n_classes=3)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    print(f"Loaded: {model.count_parameters()} params")

    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # True baseline
    baseline_val = evaluate(model, val_ld, criterion, device)
    baseline_test = evaluate(model, test_ld, criterion, device)
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")

    # Slow pruner: ~795 steps/epoch (204K/256), prune every 400 steps → ~2 prunes/epoch
    # 1024 W_hh weights, so ~512 epochs to fully prune. Gives lots of recovery time.
    pruner = MagnitudePruner(
        model,
        target_sparsity=1.0,
        prune_every=400,
        prune_count=1,
        target_layers=["weight_hh"],
    )

    print(f"Prunable: {pruner.prunable_layers()}")
    print(f"Prunable params: {pruner.n_total()}/{pruner.n_total_all()}")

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

    config_info = (f"FI-2010 h32 | W_hh=1024 | "
                   f"baseline_val={baseline_val['acc']:.1%}")

    global_step = 0
    best_val_acc = 0.0

    for epoch in range(1, 601):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for X, y in train_ld:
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

            global_step += 1
            train_loss_sum += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += len(y)

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val = evaluate(model, val_ld, criterion, device)
        test = evaluate(model, test_ld, criterion, device)

        phase = "recovery" if pruner.should_stop_pruning() else "pruning"
        current_lr = optimizer.param_groups[0]["lr"]
        n_active = pruner.n_active()
        sp = pruner.sparsity()
        acc_drop = baseline_val["acc"] - val["acc"]

        row = {
            "epoch": epoch, "step": global_step,
            "train_loss": train_loss, "val_loss": val["loss"],
            "test_loss": test["loss"],
            "train_acc": train_acc, "val_acc": val["acc"],
            "test_acc": test["acc"],
            "sparsity": sp,
            "sparsity_overall": pruner.sparsity_overall(),
            "n_active": n_active, "n_total": pruner.n_total(),
            "n_active_all": pruner.n_active_all(),
            "n_total_all": pruner.n_total_all(),
            "phase": phase, "lr": current_lr,
        }
        layer_sp = pruner.sparsity_per_layer()
        for n in layer_names:
            row[f"sparsity_{n}"] = layer_sp.get(n, 0.0)

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(f"E{epoch:03d} [{phase:8s}] "
              f"t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} "
              f"W_hh={sp*100:.1f}% ({n_active}/1024) "
              f"Δv={acc_drop:+.1%}")

        if epoch % 10 == 0:
            plot_sparsify_dashboard(log_path, config_info=config_info)

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_sparse_best.pt")

        # Save at each new sparsity level
        if epoch % 25 == 0:
            torch.save(model.state_dict(), OUT_DIR / f"model_active_{n_active}.pt")

        if n_active == 0:
            print("All W_hh pruned.")
            break

    torch.save(model.state_dict(), OUT_DIR / "model_sparse_final.pt")
    torch.save(pruner.masks, OUT_DIR / "masks.pt")
    plot_sparsify_dashboard(log_path, config_info=config_info)

    test = evaluate(model, test_ld, criterion, device)
    print(f"\n=== DONE ===")
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")
    print(f"Best sparse val: {best_val_acc:.2%}")
    print(f"Final test: {test['acc']:.2%}")
    print(f"W_hh: {pruner.sparsity():.1%} ({pruner.n_active()}/{pruner.n_total()})")
