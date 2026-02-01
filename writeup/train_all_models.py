"""
Train all models for the sparsity scaling study.

Models:
  - RNN:         h=8, h=16, h=32
  - Transformer: d=8, d=16, d=32

Each trained until convergence, checkpoints saved.
Later scripts handle pruning, compiling, and benchmarking.

Watch progress:
    tail -f writeup/train_all.log
"""
import sys
import json
import time
import csv
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC, evaluate as eval_rnn
from train_fi2010_transformer import MicroTransformer, evaluate as eval_trans

DATA_DIR = ROOT / "data" / "fi2010"
OUT_DIR = ROOT / "writeup" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = ROOT / "writeup" / "train_all.log"
CSV_DIR = ROOT / "writeup" / "training_curves"
CSV_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def train_epoch_rnn(model, train_ld, criterion, optimizer):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for X, y in train_ld:
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total}


def train_epoch_trans(model, train_ld, criterion, optimizer):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for X, y in train_ld:
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += len(y)
    return {"loss": loss_sum / total, "acc": correct / total}


def train_rnn(hidden_dim, train_ld, val_ld, test_ld, epochs=100, lr=1e-3):
    tag = f"rnn_h{hidden_dim}"
    config = Config(
        hidden_dim=hidden_dim, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(40)],
        seq_len=100,
    )
    model = MicroRNN_MC(config, n_classes=3)
    n_params = model.count_parameters()
    log(f"  {tag}: {n_params:,} params")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    patience = 30  # stop if no improvement for 30 epochs

    # CSV for training curve
    csv_path = CSV_DIR / f"{tag}.csv"
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(1, epochs + 1):
        train = train_epoch_rnn(model, train_ld, criterion, optimizer)
        val = eval_rnn(model, val_ld, criterion, "cpu")

        writer.writerow([epoch,
                         f"{train['loss']:.5f}", f"{train['acc']:.4f}",
                         f"{val['loss']:.5f}", f"{val['acc']:.4f}"])
        csv_file.flush()

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            log(f"  {tag} E{epoch:03d}: train_loss={train['loss']:.4f} train_acc={train['acc']:.1%} | val_loss={val['loss']:.4f} val_acc={val['acc']:.1%} (best={best_val_acc:.1%} @E{best_epoch})")

        if patience_counter >= patience and epoch >= 40:
            log(f"  {tag} Early stopping at E{epoch} (no improvement for {patience} epochs)")
            break

    csv_file.close()

    # Final eval with best model
    model.load_state_dict(best_state)
    val = eval_rnn(model, val_ld, criterion, "cpu")
    test = eval_rnn(model, test_ld, criterion, "cpu")

    # Save checkpoint
    ckpt_path = OUT_DIR / f"{tag}.pt"
    torch.save(best_state, ckpt_path)

    result = {
        "model": tag,
        "arch": "rnn",
        "hidden_dim": hidden_dim,
        "n_params": n_params,
        "val_acc": round(val["acc"], 4),
        "test_acc": round(test["acc"], 4),
        "val_loss": round(val["loss"], 5),
        "test_loss": round(test["loss"], 5),
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "checkpoint": str(ckpt_path),
        "csv": str(csv_path),
    }
    log(f"  {tag} DONE: val={val['acc']:.2%} test={test['acc']:.2%} params={n_params:,} (best @E{best_epoch})")
    return result


def train_transformer(d_model, dim_ff, train_ld, val_ld, test_ld, epochs=200, lr=1e-3):
    tag = f"trans_d{d_model}"
    model = MicroTransformer(
        n_features=40, d_model=d_model, nhead=1,
        dim_feedforward=dim_ff, seq_len=100, n_classes=3, bias=False,
    )
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  {tag}: {n_params:,} params (d_model={d_model}, dim_ff={dim_ff})")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0
    best_state = None
    best_epoch = 0
    patience_counter = 0
    patience = 40  # transformers can be slower to converge

    # CSV for training curve
    csv_path = CSV_DIR / f"{tag}.csv"
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    for epoch in range(1, epochs + 1):
        train = train_epoch_trans(model, train_ld, criterion, optimizer)
        val = eval_trans(model, val_ld, criterion, "cpu")

        writer.writerow([epoch,
                         f"{train['loss']:.5f}", f"{train['acc']:.4f}",
                         f"{val['loss']:.5f}", f"{val['acc']:.4f}"])
        csv_file.flush()

        if val["acc"] > best_val_acc:
            best_val_acc = val["acc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            log(f"  {tag} E{epoch:03d}: train_loss={train['loss']:.4f} train_acc={train['acc']:.1%} | val_loss={val['loss']:.4f} val_acc={val['acc']:.1%} (best={best_val_acc:.1%} @E{best_epoch})")

        if patience_counter >= patience and epoch >= 60:
            log(f"  {tag} Early stopping at E{epoch} (no improvement for {patience} epochs)")
            break

    csv_file.close()

    # Final eval with best model
    model.load_state_dict(best_state)
    val = eval_trans(model, val_ld, criterion, "cpu")
    test = eval_trans(model, test_ld, criterion, "cpu")

    # Save checkpoint
    ckpt_path = OUT_DIR / f"{tag}.pt"
    torch.save(best_state, ckpt_path)

    result = {
        "model": tag,
        "arch": "transformer",
        "d_model": d_model,
        "dim_ff": dim_ff,
        "n_params": n_params,
        "val_acc": round(val["acc"], 4),
        "test_acc": round(test["acc"], 4),
        "val_loss": round(val["loss"], 5),
        "test_loss": round(test["loss"], 5),
        "best_epoch": best_epoch,
        "total_epochs": epoch,
        "checkpoint": str(ckpt_path),
        "csv": str(csv_path),
    }
    log(f"  {tag} DONE: val={val['acc']:.2%} test={test['acc']:.2%} params={n_params:,} (best @E{best_epoch})")
    return result


def main():
    # Clear log and old checkpoints
    with open(LOG_FILE, "w") as f:
        f.write(f"=== Training all models — {datetime.now().isoformat()} ===\n\n")

    log("Loading FI-2010 data...")
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )
    log("Data loaded.")

    all_results = []

    # ==================== RNNs ====================
    log("\n========== TRAINING RNNs ==========")
    for h in [8, 16, 32]:
        log(f"\n--- RNN h={h} ---")
        r = train_rnn(h, train_ld, val_ld, test_ld, epochs=100, lr=1e-3)
        all_results.append(r)
        with open(OUT_DIR / "train_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # ==================== Transformers ====================
    log("\n========== TRAINING TRANSFORMERS ==========")
    for d_model, dim_ff in [(8, 32), (16, 64), (32, 128)]:
        log(f"\n--- Transformer d_model={d_model} ---")
        r = train_transformer(d_model, dim_ff, train_ld, val_ld, test_ld, epochs=200, lr=1e-3)
        all_results.append(r)
        with open(OUT_DIR / "train_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # ==================== Summary ====================
    log("\n\n========== FINAL SUMMARY ==========")
    log(f"{'Model':>15s} {'Params':>8s} {'Val':>8s} {'Test':>8s} {'BestE':>6s}")
    log("-" * 50)
    for r in all_results:
        log(f"{r['model']:>15s} {r['n_params']:>8,} {r['val_acc']:>7.1%} {r['test_acc']:>7.1%} {r['best_epoch']:>6d}")
    log("=" * 50)
    log(f"Checkpoints: writeup/checkpoints/")
    log(f"CSVs:        writeup/training_curves/")
    log(f"Next: python3 writeup/prune_and_benchmark.py")


if __name__ == "__main__":
    main()
