"""
Gentle transformer pruning using gradient-based sensitivity.

Strategy:
  1. Start from trained model (65% val, 64% test)
  2. Compute gradient-based importance: |weight * gradient| (Fisher proxy)
  3. Prune in small steps (1% at a time), evaluate after each
  4. Track per-layer sparsity and find the sweet spot
  5. Optional: fine-tune for a few epochs after pruning
"""
import sys
import json
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "training"))

from train_fi2010_transformer import MicroTransformer, evaluate
from data_fi2010 import prepare_fi2010

DATA_DIR = ROOT / "data" / "fi2010"
CHECKPOINT = ROOT / "training" / "runs_fi2010_transformer" / "d32_k100_T100" / "model_best.pt"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRUNABLE_LAYERS = [
    "input_proj.weight",
    "transformer.layers.0.self_attn.in_proj_weight",
    "transformer.layers.0.self_attn.out_proj.weight",
    "transformer.layers.0.linear1.weight",
    "transformer.layers.0.linear2.weight",
    "output.weight",
]

SHORT_NAMES = {
    "input_proj.weight": "input_proj",
    "transformer.layers.0.self_attn.in_proj_weight": "attn_qkv",
    "transformer.layers.0.self_attn.out_proj.weight": "attn_out",
    "transformer.layers.0.linear1.weight": "ffn_up",
    "transformer.layers.0.linear2.weight": "ffn_down",
    "output.weight": "output",
}


def load_model():
    model = MicroTransformer(
        n_features=40, d_model=32, nhead=1,
        dim_feedforward=128, seq_len=100, n_classes=3, bias=False,
    )
    sd = torch.load(CHECKPOINT, weights_only=True)
    model.load_state_dict(sd)
    return model


def get_masks(model):
    """Get current binary masks for prunable layers."""
    masks = {}
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            masks[name] = (p.data != 0).float()
    return masks


def apply_masks(model, masks):
    """Zero out weights where mask is 0."""
    for name, p in model.named_parameters():
        if name in masks:
            p.data.mul_(masks[name])


def sparsity_stats(model):
    """Return overall and per-layer sparsity."""
    total_z, total_n = 0, 0
    per_layer = {}
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            n = p.numel()
            z = (p.data == 0).sum().item()
            total_z += z
            total_n += n
            per_layer[SHORT_NAMES.get(name, name)] = {
                "sparsity": z / n,
                "zeros": z,
                "total": n,
                "active": n - z,
            }
    return total_z / total_n, per_layer


def compute_gradient_importance(model, loader, criterion, device, n_batches=8):
    """
    Compute importance scores using |weight * grad| (Fisher Information proxy).
    This is MUCH faster than brute-force: just one backward pass.
    """
    model.train()
    # Accumulate gradients over several batches
    model.zero_grad()

    total_samples = 0
    for i, (X, y) in enumerate(loader):
        if i >= n_batches:
            break
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        total_samples += len(y)

    # Importance = |weight * gradient|
    importance = {}
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS and p.grad is not None:
            importance[name] = (p.data * p.grad).abs() / total_samples

    model.zero_grad()
    model.eval()
    return importance


def prune_by_importance(model, importance, masks, target_sparsity):
    """Prune to target sparsity using importance scores, respecting existing masks."""
    # Gather all alive weight importances
    all_scores = []
    for name in PRUNABLE_LAYERS:
        if name in importance:
            imp = importance[name].flatten()
            mask = masks[name].flatten()
            # Only consider currently alive weights
            alive_idx = (mask > 0).nonzero(as_tuple=True)[0]
            for idx in alive_idx:
                all_scores.append((name, idx.item(), imp[idx].item()))

    # Sort by importance ascending (least important first)
    all_scores.sort(key=lambda x: x[2])

    total_prunable = sum(p.numel() for name, p in model.named_parameters() if name in PRUNABLE_LAYERS)
    target_zeros = int(total_prunable * target_sparsity)
    current_zeros = sum((masks[name] == 0).sum().item() for name in masks)
    n_to_prune = target_zeros - int(current_zeros)

    if n_to_prune <= 0:
        return masks

    # Prune the least important
    new_masks = {name: mask.clone() for name, mask in masks.items()}
    pruned = 0
    for name, idx, score in all_scores:
        if pruned >= n_to_prune:
            break
        new_masks[name].flatten()[idx] = 0.0
        pruned += 1

    # Apply masks to model
    apply_masks(model, new_masks)
    return new_masks


def finetune(model, loader, criterion, optimizer, device, masks, epochs=3):
    """Brief finetuning after pruning, re-applying masks after each step."""
    for ep in range(epochs):
        model.train()
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            # Re-zero pruned weights
            apply_masks(model, masks)


if __name__ == "__main__":
    device = "cpu"

    print("Loading data...")
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )
    criterion = nn.CrossEntropyLoss()

    # Baseline
    model = load_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_prunable = sum(p.numel() for name, p in model.named_parameters() if name in PRUNABLE_LAYERS)

    baseline_val = evaluate(model, val_ld, criterion, device)
    baseline_test = evaluate(model, test_ld, criterion, device)
    print(f"Baseline: val={baseline_val['acc']:.2%}, test={baseline_test['acc']:.2%}")
    print(f"Total params: {n_params:,}, Prunable: {n_prunable:,}")

    # ── Iterative prune-and-finetune ──
    # Prune 5% at a time, finetune 3 epochs, recompute importance, repeat
    masks = get_masks(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    results = [{
        "sparsity": 0.0,
        "val_acc": baseline_val["acc"],
        "test_acc": baseline_test["acc"],
        "val_loss": baseline_val["loss"],
        "test_loss": baseline_test["loss"],
        "finetuned": False,
    }]

    STEP = 0.05  # 5% increments
    MAX_SPARSITY = 0.90
    ACC_FLOOR = baseline_val["acc"] - 0.05  # stop if we drop >5% val acc

    sp = 0.0
    print(f"\n{'='*70}")
    print(f"Iterative pruning: {STEP*100:.0f}% steps, finetune 3 epochs each")
    print(f"Floor: val acc >= {ACC_FLOOR:.2%}")
    print(f"{'='*70}\n")

    while sp + STEP <= MAX_SPARSITY:
        sp += STEP

        # Recompute importance with current model
        importance = compute_gradient_importance(model, train_ld, criterion, device, n_batches=8)

        # Prune to new target
        masks = prune_by_importance(model, importance, masks, sp)

        # Evaluate before finetuning
        pre_ft = evaluate(model, val_ld, criterion, device)

        # Finetune
        finetune(model, train_ld, criterion, optimizer, device, masks, epochs=3)

        # Evaluate after finetuning
        post_ft_val = evaluate(model, val_ld, criterion, device)
        post_ft_test = evaluate(model, test_ld, criterion, device)
        actual_sp, layer_sp = sparsity_stats(model)

        recovery = post_ft_val["acc"] - pre_ft["acc"]

        layer_str = " | ".join(f"{k}:{v['sparsity']*100:.0f}%" for k, v in layer_sp.items())
        print(f"Sparsity {actual_sp*100:5.1f}%: "
              f"pre_ft={pre_ft['acc']:.2%} -> post_ft val={post_ft_val['acc']:.2%} test={post_ft_test['acc']:.2%} "
              f"(recovery={recovery:+.2%})")
        print(f"  Layers: {layer_str}")

        results.append({
            "target_sparsity": sp,
            "actual_sparsity": actual_sp,
            "val_acc": post_ft_val["acc"],
            "test_acc": post_ft_test["acc"],
            "val_acc_pre_ft": pre_ft["acc"],
            "val_loss": post_ft_val["loss"],
            "test_loss": post_ft_test["loss"],
            "recovery": recovery,
            "layer_sparsity": {k: v["sparsity"] for k, v in layer_sp.items()},
            "layer_active": {k: v["active"] for k, v in layer_sp.items()},
            "finetuned": True,
        })

        if post_ft_val["acc"] < ACC_FLOOR:
            print(f"\n  Val acc {post_ft_val['acc']:.2%} below floor {ACC_FLOOR:.2%}, stopping.")
            break

    # ── Final results ──
    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")

    final_sp, final_layers = sparsity_stats(model)
    final_val = evaluate(model, val_ld, criterion, device)
    final_test = evaluate(model, test_ld, criterion, device)

    print(f"Final sparsity: {final_sp*100:.1f}%")
    print(f"Val:  {final_val['acc']:.2%} (baseline: {baseline_val['acc']:.2%}, drop: {(baseline_val['acc']-final_val['acc'])*100:.1f}pp)")
    print(f"Test: {final_test['acc']:.2%} (baseline: {baseline_test['acc']:.2%}, drop: {(baseline_test['acc']-final_test['acc'])*100:.1f}pp)")
    print(f"\nPer-layer:")
    for k, v in final_layers.items():
        print(f"  {k:15s}: {v['sparsity']*100:5.1f}% sparse  ({v['active']}/{v['total']} active)")

    # Save checkpoint
    torch.save(model.state_dict(), OUT_DIR / "checkpoint_pruned.pt")

    # Save results
    with open(OUT_DIR / "gentle_pruning_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ── Plot ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"MicroTransformer Pruning (iterative prune+finetune)", fontsize=13, fontweight="bold")

    sps = [r.get("actual_sparsity", r.get("sparsity", 0)) * 100 for r in results]
    val_accs = [r["val_acc"] * 100 for r in results]
    test_accs = [r["test_acc"] * 100 for r in results]

    ax1.plot(sps, val_accs, "o-", label="Val (post-finetune)", color="#e74c3c", linewidth=2)
    ax1.plot(sps, test_accs, "s--", label="Test (post-finetune)", color="#2ecc71", linewidth=2)

    # Also plot pre-finetune val for comparison
    pre_ft_accs = [r.get("val_acc_pre_ft", r["val_acc"]) * 100 for r in results]
    ax1.plot(sps, pre_ft_accs, "x:", label="Val (pre-finetune)", color="#e74c3c", alpha=0.4, linewidth=1)

    ax1.axhline(baseline_val["acc"] * 100, color="gray", linestyle=":", alpha=0.4)
    ax1.axhline(ACC_FLOOR * 100, color="gray", linestyle="--", alpha=0.5, label=f"5% drop floor")
    ax1.set_xlabel("Sparsity (%)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy vs Sparsity")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Per-layer sparsity at each step
    layer_names = list(SHORT_NAMES.values())
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
    for i, lname in enumerate(layer_names):
        layer_sps = []
        for r in results:
            if "layer_sparsity" in r:
                layer_sps.append(r["layer_sparsity"].get(lname, 0) * 100)
            else:
                layer_sps.append(0)
        ax2.plot(sps, layer_sps, "o-", label=lname, color=colors[i % len(colors)], linewidth=1.5, markersize=4)

    ax2.set_xlabel("Overall Sparsity (%)")
    ax2.set_ylabel("Layer Sparsity (%)")
    ax2.set_title("Per-Layer Sparsity Distribution")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "gentle_pruning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved gentle_pruning.png")
    print("Done!")
