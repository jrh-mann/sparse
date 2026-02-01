"""
Prune all models from 0% to 90% sparsity.

Uses the same approach as the working prune_gentle.py:
  - Fisher importance (|weight * grad|), recomputed each step
  - Prune 5% at a time
  - 3 full epochs of finetuning after each prune step
  - LR = 5e-4 (AdamW)
  - Checkpoint every 5%

Outputs:
  writeup/pruned_checkpoints/<model>_s<sparsity>.pt
  writeup/pruning_results/<model>.csv
  writeup/pruning_results/all_results.json

Watch progress:
    tail -f writeup/prune_all.log
"""
import sys
import json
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
CKPT_DIR = ROOT / "writeup" / "checkpoints"
PRUNED_DIR = ROOT / "writeup" / "pruned_checkpoints"
RESULTS_DIR = ROOT / "writeup" / "pruning_results"
PRUNED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = ROOT / "writeup" / "prune_all.log"

FT_LR = 5e-4
FT_EPOCHS = 3
PRUNE_STEP = 0.05  # 5% at a time
MAX_SPARSITY = 0.90


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def get_prunable_names_rnn(model):
    return [n for n, _ in model.named_parameters() if 'weight' in n]

def get_prunable_names_trans(model):
    skip = ('norm', 'pos_enc')
    return [n for n, _ in model.named_parameters()
            if 'weight' in n and not any(s in n for s in skip)]


def count_total(model, prunable_names):
    return sum(model.state_dict()[n].numel() for n in prunable_names)


def sparsity_stats(model, prunable_names):
    sd = model.state_dict()
    total_z, total_n = 0, 0
    per_layer = {}
    for name in prunable_names:
        w = sd[name]
        n = w.numel()
        z = (w == 0).sum().item()
        total_z += z
        total_n += n
        per_layer[name] = {
            "sparsity": round(z / n, 4),
            "active": n - z,
            "total": n,
        }
    return total_z / max(total_n, 1), per_layer


def get_masks(model, prunable_names):
    sd = model.state_dict()
    return {name: (sd[name] != 0).float() for name in prunable_names}


def apply_masks(model, masks):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in masks:
                param.data.mul_(masks[name])


def compute_importance(model, train_ld, criterion, device, n_batches=8):
    """Fisher proxy: |weight * grad| accumulated over n_batches."""
    model.train()
    model.zero_grad()
    total_samples = 0
    for i, (X, y) in enumerate(train_ld):
        if i >= n_batches:
            break
        X, y = X.to(device), y.to(device)
        loss = criterion(model(X), y)
        loss.backward()
        total_samples += len(y)

    importance = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            importance[name] = (param.data * param.grad).abs() / total_samples
        else:
            importance[name] = param.data.abs()
    model.zero_grad()
    model.eval()
    return importance


def prune_to_target(model, prunable_names, importance, masks, target_sparsity):
    """Prune globally to target sparsity using importance scores."""
    # Gather all alive weights with their importance
    all_scores = []
    for name in prunable_names:
        if name in importance:
            imp = importance[name].flatten()
            mask = masks[name].flatten()
            alive_idx = (mask > 0).nonzero(as_tuple=True)[0]
            for idx in alive_idx:
                all_scores.append((name, idx.item(), imp[idx].item()))

    all_scores.sort(key=lambda x: x[2])

    total_prunable = sum(model.state_dict()[n].numel() for n in prunable_names)
    target_zeros = int(total_prunable * target_sparsity)
    current_zeros = sum((masks[name] == 0).sum().item() for name in masks)
    n_to_prune = int(target_zeros - current_zeros)

    if n_to_prune <= 0:
        return masks

    new_masks = {name: mask.clone() for name, mask in masks.items()}
    pruned = 0
    for name, idx, score in all_scores:
        if pruned >= n_to_prune:
            break
        new_masks[name].flatten()[idx] = 0.0
        pruned += 1

    apply_masks(model, new_masks)
    return new_masks


def finetune_epochs(model, train_ld, criterion, optimizer, masks, device, epochs=3):
    """Full-epoch finetuning with mask re-application after each step."""
    for ep in range(epochs):
        model.train()
        for X, y in train_ld:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            apply_masks(model, masks)


def prune_model(model_cfg, train_ld, val_ld, test_ld):
    tag = model_cfg["tag"]
    log(f"\n{'='*60}")
    log(f"  PRUNING: {tag}")
    log(f"{'='*60}")

    device = "cpu"
    criterion = nn.CrossEntropyLoss()

    model = model_cfg["build"]()
    model.load_state_dict(torch.load(CKPT_DIR / f"{tag}.pt", weights_only=True))
    model.to(device)

    prunable_names = model_cfg["prunable_fn"](model)
    total_params = count_total(model, prunable_names)

    log(f"  Total prunable: {total_params}")
    log(f"  LR: {FT_LR}, FT epochs: {FT_EPOCHS}, step: {PRUNE_STEP*100:.0f}%")

    optimizer = torch.optim.AdamW(model.parameters(), lr=FT_LR)
    masks = get_masks(model, prunable_names)

    # CSV
    csv_path = RESULTS_DIR / f"{tag}.csv"
    csv_file = open(csv_path, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "target_sparsity", "actual_sparsity",
        "val_acc", "val_loss",
        "test_acc", "test_loss",
        "val_acc_pre_ft",
        "active_params", "total_params",
        "layer_sparsity_json",
    ])

    results = []

    # Baseline at 0%
    val = model_cfg["eval_fn"](model, val_ld, criterion, device)
    test = model_cfg["eval_fn"](model, test_ld, criterion, device)
    log(f"  0% sparse: val={val['acc']:.2%} test={test['acc']:.2%} active={total_params}/{total_params}")

    torch.save(model.state_dict(), PRUNED_DIR / f"{tag}_s00.pt")
    writer.writerow(["0.00", "0.0000",
                     f"{val['acc']:.4f}", f"{val['loss']:.5f}",
                     f"{test['acc']:.4f}", f"{test['loss']:.5f}",
                     f"{val['acc']:.4f}",
                     total_params, total_params, json.dumps({})])
    csv_file.flush()
    results.append({
        "model": tag, "target_sparsity": 0.0, "actual_sparsity": 0.0,
        "val_acc": round(val["acc"], 4), "test_acc": round(test["acc"], 4),
        "val_loss": round(val["loss"], 5), "test_loss": round(test["loss"], 5),
        "active_params": total_params, "total_params": total_params,
    })

    # Iterative prune-and-finetune
    sp = 0.0
    while sp + PRUNE_STEP <= MAX_SPARSITY + 0.001:
        sp += PRUNE_STEP
        sp = round(sp, 2)

        # Recompute importance
        importance = compute_importance(model, train_ld, criterion, device)

        # Prune to new target
        masks = prune_to_target(model, prunable_names, importance, masks, sp)

        # Eval before finetuning
        pre_ft = model_cfg["eval_fn"](model, val_ld, criterion, device)

        # Finetune 3 full epochs
        finetune_epochs(model, train_ld, criterion, optimizer, masks, device, epochs=FT_EPOCHS)

        # Eval after finetuning
        val = model_cfg["eval_fn"](model, val_ld, criterion, device)
        test = model_cfg["eval_fn"](model, test_ld, criterion, device)
        actual_sp, layer_sp = sparsity_stats(model, prunable_names)
        alive = sum(v["active"] for v in layer_sp.values())
        recovery = val["acc"] - pre_ft["acc"]

        log(f"  {sp:.0%} sparse: pre_ft={pre_ft['acc']:.2%} -> val={val['acc']:.2%} test={test['acc']:.2%} "
            f"(recovery={recovery:+.2%}) active={alive}/{total_params}")

        ckpt_name = f"{tag}_s{int(sp*100):02d}.pt"
        torch.save(model.state_dict(), PRUNED_DIR / ckpt_name)

        writer.writerow([
            f"{sp:.2f}", f"{actual_sp:.4f}",
            f"{val['acc']:.4f}", f"{val['loss']:.5f}",
            f"{test['acc']:.4f}", f"{test['loss']:.5f}",
            f"{pre_ft['acc']:.4f}",
            alive, total_params, json.dumps(layer_sp),
        ])
        csv_file.flush()

        results.append({
            "model": tag,
            "target_sparsity": sp,
            "actual_sparsity": round(actual_sp, 4),
            "val_acc": round(val["acc"], 4),
            "test_acc": round(test["acc"], 4),
            "val_loss": round(val["loss"], 5),
            "test_loss": round(test["loss"], 5),
            "val_acc_pre_ft": round(pre_ft["acc"], 4),
            "recovery": round(recovery, 4),
            "active_params": alive,
            "total_params": total_params,
            "checkpoint": ckpt_name,
        })

    csv_file.close()
    log(f"  {tag} done — CSV: {csv_path}")
    return results


# ========== MODEL CONFIGS ==========

MODELS = [
    {
        "tag": "rnn_h8", "arch": "rnn",
        "build": lambda: MicroRNN_MC(Config(hidden_dim=8, n_layers=1, bias=False,
                     features=[f"lob_{i}" for i in range(40)], seq_len=100), n_classes=3),
        "prunable_fn": get_prunable_names_rnn,
        "eval_fn": eval_rnn,
    },
    {
        "tag": "rnn_h16", "arch": "rnn",
        "build": lambda: MicroRNN_MC(Config(hidden_dim=16, n_layers=1, bias=False,
                     features=[f"lob_{i}" for i in range(40)], seq_len=100), n_classes=3),
        "prunable_fn": get_prunable_names_rnn,
        "eval_fn": eval_rnn,
    },
    {
        "tag": "rnn_h32", "arch": "rnn",
        "build": lambda: MicroRNN_MC(Config(hidden_dim=32, n_layers=1, bias=False,
                     features=[f"lob_{i}" for i in range(40)], seq_len=100), n_classes=3),
        "prunable_fn": get_prunable_names_rnn,
        "eval_fn": eval_rnn,
    },
    {
        "tag": "trans_d8", "arch": "transformer",
        "build": lambda: MicroTransformer(n_features=40, d_model=8, nhead=1,
                     dim_feedforward=32, seq_len=100, n_classes=3, bias=False),
        "prunable_fn": get_prunable_names_trans,
        "eval_fn": eval_trans,
    },
    {
        "tag": "trans_d16", "arch": "transformer",
        "build": lambda: MicroTransformer(n_features=40, d_model=16, nhead=1,
                     dim_feedforward=64, seq_len=100, n_classes=3, bias=False),
        "prunable_fn": get_prunable_names_trans,
        "eval_fn": eval_trans,
    },
    {
        "tag": "trans_d32", "arch": "transformer",
        "build": lambda: MicroTransformer(n_features=40, d_model=32, nhead=1,
                     dim_feedforward=128, seq_len=100, n_classes=3, bias=False),
        "prunable_fn": get_prunable_names_trans,
        "eval_fn": eval_trans,
    },
]


def main():
    with open(LOG_FILE, "w") as f:
        f.write(f"=== Prune all models — {datetime.now().isoformat()} ===\n\n")

    log("Loading FI-2010 data...")
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )
    log("Data loaded.")

    all_results = []

    for model_cfg in MODELS:
        results = prune_model(model_cfg, train_ld, val_ld, test_ld)
        all_results.extend(results)
        with open(RESULTS_DIR / "all_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # Summary
    log(f"\n\n{'='*70}")
    log("PRUNING SUMMARY")
    log(f"{'='*70}")
    log(f"{'Model':>12s} {'Sparsity':>9s} {'Val':>7s} {'Test':>7s} {'Active':>10s}")
    log("-" * 55)
    for r in all_results:
        log(f"{r['model']:>12s} {r['target_sparsity']:>8.0%} {r['val_acc']:>6.1%} {r['test_acc']:>6.1%} {r['active_params']:>6d}/{r['total_params']}")
    log(f"{'='*70}")


if __name__ == "__main__":
    main()
