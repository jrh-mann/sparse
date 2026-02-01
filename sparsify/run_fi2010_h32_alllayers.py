"""
Sparsify h=32 FI-2010 with sensitivity-aware pruning on ALL layers.

Phase 1 (0-40%): Standard magnitude pruning (fast, safe zone)
Phase 2 (40%+): Sensitivity pruning — check each candidate against a val batch

All layers pruned: W_ih (40x32=1280), W_hh (32x32=1024), output (3x32=96)
Total prunable: 2400 params
"""
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from data_fi2010 import prepare_fi2010
from sparsifier import MagnitudePruner, SensitivityPruner
from plot_sparse import plot_sparsify_dashboard
from train_fi2010 import MicroRNN_MC, evaluate

DATA_DIR = Path(__file__).parent.parent / "data" / "fi2010"
CHECKPOINT = Path(__file__).parent.parent / "training" / "runs_fi2010" / "h32_k100_T100" / "model_best.pt"
OUT_DIR = Path("sparsify/runs/fi2010_h32_alllayers")

PHASE1_TARGET = 0.40  # magnitude pruning up to here
PHASE2_LOSS_THRESHOLD = 0.02  # 2% relative loss increase per weight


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

    baseline_val = evaluate(model, val_ld, criterion, device)
    baseline_test = evaluate(model, test_ld, criterion, device)
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")

    # Grab val batches for sensitivity checks
    val_batches_X, val_batches_y = [], []
    for i, (X, y) in enumerate(val_ld):
        val_batches_X.append(X)
        val_batches_y.append(y)
        if i >= 3:  # 4 batches = ~1024 samples
            break
    sens_X = torch.cat(val_batches_X)
    sens_y = torch.cat(val_batches_y)
    print(f"Sensitivity batch: {sens_X.shape[0]} samples")

    # ── Phase 1: Magnitude pruning to 40% (ALL layers) ──
    print(f"\n{'='*60}")
    print(f"PHASE 1: Magnitude pruning to {PHASE1_TARGET:.0%} (all layers)")
    print(f"{'='*60}")

    pruner = MagnitudePruner(
        model, target_sparsity=PHASE1_TARGET,
        prune_every=400, prune_count=1,
        target_layers=None,  # ALL layers
    )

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

    config_info = "FI-2010 h32 all-layers | mag→sens at 40%"
    global_step = 0
    best_val_acc = 0.0
    epoch = 0

    def log_epoch(epoch, global_step, train_loss, train_acc, val, test, pruner, phase):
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

    step_counter = [global_step]

    def train_one_epoch(model, pruner, optimizer, criterion, train_ld, device):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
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
            step_counter[0] += 1
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
        return loss_sum / total, correct / total

    # Phase 1 loop
    while not pruner.should_stop_pruning():
        epoch += 1
        train_loss, train_acc = train_one_epoch(model, pruner, optimizer, criterion, train_ld, device)
        val = evaluate(model, val_ld, criterion, device)
        test = evaluate(model, test_ld, criterion, device)
        log_epoch(epoch, step_counter[0], train_loss, train_acc, val, test, pruner, "mag_prune")

        n_active = pruner.n_active()
        n_total = pruner.n_total()
        sp = pruner.sparsity()
        drop = baseline_val["acc"] - val["acc"]
        print(f"E{epoch:03d} [mag     ] t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} "
              f"all={sp*100:.1f}% ({n_active}/{n_total}) Δv={drop:+.1%}")

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_sparse_best.pt")

        if epoch % 10 == 0:
            plot_sparsify_dashboard(log_path, config_info=config_info)

    print(f"\nPhase 1 done: {pruner.sparsity():.1%} sparse, {pruner.n_active()}/{pruner.n_total()} active")

    # ── Phase 2: Sensitivity pruning (ALL layers) ──
    print(f"\n{'='*60}")
    print(f"PHASE 2: Sensitivity pruning (threshold={PHASE2_LOSS_THRESHOLD:.0%}, all layers)")
    print(f"{'='*60}")

    sens_pruner = SensitivityPruner(
        model, target_sparsity=1.0,
        prune_every=400, prune_count=1,
        target_layers=None,  # ALL layers
        loss_threshold=PHASE2_LOSS_THRESHOLD,
        max_candidates=100,
        criterion=criterion,
    )
    # Copy masks from phase 1
    for name in sens_pruner.masks:
        sens_pruner.masks[name].copy_(pruner.masks[name])
    sens_pruner.apply_masks()

    sens_pruner.set_val_batch(sens_X, sens_y)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    prev_active = sens_pruner.n_active()
    stall_count = 0

    for ep2 in range(600):
        epoch += 1
        train_loss, train_acc = train_one_epoch(model, sens_pruner, optimizer, criterion, train_ld, device)
        val = evaluate(model, val_ld, criterion, device)
        test = evaluate(model, test_ld, criterion, device)
        log_epoch(epoch, step_counter[0], train_loss, train_acc, val, test, sens_pruner, "sens_prune")

        n_active = sens_pruner.n_active()
        n_total = sens_pruner.n_total()
        sp = sens_pruner.sparsity()
        drop = baseline_val["acc"] - val["acc"]

        # Per-layer sparsity for display
        lsp = sens_pruner.sparsity_per_layer()
        sp_ih = lsp.get("rnn.weight_ih_l0", 0)
        sp_hh = lsp.get("rnn.weight_hh_l0", 0)
        sp_out = lsp.get("output.weight", 0)

        if epoch % 20 == 0:
            batches_X, batches_y = [], []
            for i, (X, y) in enumerate(val_ld):
                batches_X.append(X)
                batches_y.append(y)
                if i >= 3:
                    break
            sens_pruner.set_val_batch(torch.cat(batches_X), torch.cat(batches_y))

        print(f"E{epoch:03d} [sens    ] t/v/te={train_acc:.1%}/{val['acc']:.1%}/{test['acc']:.1%} "
              f"all={sp*100:.1f}% ({n_active}/{n_total}) "
              f"ih={sp_ih*100:.0f}% hh={sp_hh*100:.0f}% out={sp_out*100:.0f}% "
              f"Δv={drop:+.1%} skip={len(sens_pruner._skipped)}")

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            torch.save(model.state_dict(), OUT_DIR / "model_sparse_best.pt")

        if epoch % 10 == 0:
            plot_sparsify_dashboard(log_path, config_info=config_info)

        if epoch % 25 == 0:
            torch.save(model.state_dict(), OUT_DIR / f"model_active_{n_active}.pt")

        if n_active == prev_active:
            stall_count += 1
        else:
            stall_count = 0
            prev_active = n_active

        if stall_count >= 20:
            print(f"Stalled for 20 epochs at {n_active} active. Stopping.")
            break

        if n_active == 0:
            break

    torch.save(model.state_dict(), OUT_DIR / "model_sparse_final.pt")
    torch.save(sens_pruner.masks, OUT_DIR / "masks.pt")
    plot_sparsify_dashboard(log_path, config_info=config_info)

    test = evaluate(model, test_ld, criterion, device)
    lsp = sens_pruner.sparsity_per_layer()
    print(f"\n{'='*60}")
    print(f"DONE")
    print(f"{'='*60}")
    print(f"Dense baseline: val={baseline_val['acc']:.2%} test={baseline_test['acc']:.2%}")
    print(f"Best sparse val: {best_val_acc:.2%}")
    print(f"Final: val={val['acc']:.2%} test={test['acc']:.2%}")
    print(f"Overall: {sens_pruner.sparsity():.1%} ({sens_pruner.n_active()}/{sens_pruner.n_total()})")
    print(f"  W_ih: {lsp.get('rnn.weight_ih_l0',0):.1%}")
    print(f"  W_hh: {lsp.get('rnn.weight_hh_l0',0):.1%}")
    print(f"  W_out: {lsp.get('output.weight',0):.1%}")
    print(f"Skipped weights: {len(sens_pruner._skipped)}")
