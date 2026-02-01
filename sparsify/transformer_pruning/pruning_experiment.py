"""
Transformer pruning experiment for MicroTransformer on FI-2010.

Steps:
  1. Load trained model, evaluate baseline accuracy
  2. Magnitude-based progressive pruning (10% to 95%) -- find break point
  3. Sensitivity-aware pruning: prune least-important weights first, 2% threshold
  4. Report per-layer sparsity
  5. Save pruned checkpoint and summary

Standalone -- does not import from sparsify/.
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

# ── paths ──
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "training"))

from train_fi2010_transformer import MicroTransformer, evaluate
from data_fi2010 import prepare_fi2010

DATA_DIR = ROOT / "data" / "fi2010"
CHECKPOINT = ROOT / "training" / "runs_fi2010_transformer" / "d32_k100_T100" / "model_best.pt"
OUT_DIR = Path(__file__).resolve().parent

# Prunable weight layer names (skip pos_enc and LayerNorm)
PRUNABLE_LAYERS = [
    "input_proj.weight",
    "transformer.layers.0.self_attn.in_proj_weight",    # QKV combined
    "transformer.layers.0.self_attn.out_proj.weight",   # attention output
    "transformer.layers.0.linear1.weight",              # FFN up
    "transformer.layers.0.linear2.weight",              # FFN down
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


def count_zeros_and_total(model):
    """Count zeros and total in prunable layers."""
    zeros, total = 0, 0
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            zeros += (p.data == 0).sum().item()
            total += p.numel()
    return zeros, total


def get_all_prunable_weights(model):
    """Return flat tensor of all prunable weight magnitudes and their indices."""
    entries = []
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            flat = p.data.abs().flatten()
            for i in range(flat.numel()):
                entries.append((name, i, flat[i].item()))
    return entries


def apply_global_magnitude_pruning(model, sparsity_frac):
    """Zero out the smallest `sparsity_frac` of prunable weights (global)."""
    # Gather all magnitudes
    all_mags = []
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            all_mags.append(p.data.abs().flatten())
    all_mags = torch.cat(all_mags)
    total = all_mags.numel()
    k = int(total * sparsity_frac)
    if k == 0:
        return
    threshold = torch.topk(all_mags, total - k, largest=True)[0][-1].item()
    # Zero out everything below threshold
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            mask = p.data.abs() >= threshold
            p.data.mul_(mask.float())


def per_layer_sparsity(model):
    """Return dict of layer_name -> sparsity fraction."""
    result = {}
    for name, p in model.named_parameters():
        if name in PRUNABLE_LAYERS:
            total = p.numel()
            zeros = (p.data == 0).sum().item()
            result[name] = zeros / total
    return result


def overall_sparsity(model):
    zeros, total = count_zeros_and_total(model)
    return zeros / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    device = "cpu"

    # ── Load data once ──
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )
    criterion = nn.CrossEntropyLoss()

    # ── 1. Baseline ──
    print("=" * 60)
    print("STEP 1: Baseline evaluation")
    print("=" * 60)
    model = load_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_prunable = sum(p.numel() for name, p in model.named_parameters() if name in PRUNABLE_LAYERS)
    print(f"Total params: {n_params:,}")
    print(f"Prunable params: {n_prunable:,}")

    baseline_val = evaluate(model, val_ld, criterion, device)
    baseline_test = evaluate(model, test_ld, criterion, device)
    print(f"Baseline val:  {baseline_val['acc']:.2%}  (loss={baseline_val['loss']:.4f})")
    print(f"Baseline test: {baseline_test['acc']:.2%}  (loss={baseline_test['loss']:.4f})")

    # ── 2. Progressive magnitude pruning ──
    print("\n" + "=" * 60)
    print("STEP 2: Progressive magnitude pruning (10% to 95%)")
    print("=" * 60)

    sparsity_levels = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    mag_results = []

    for sp in sparsity_levels:
        m = load_model().to(device)
        apply_global_magnitude_pruning(m, sp)
        actual_sp = overall_sparsity(m)
        val_r = evaluate(m, val_ld, criterion, device)
        test_r = evaluate(m, test_ld, criterion, device)
        val_drop = baseline_val["acc"] - val_r["acc"]
        mag_results.append({
            "target_sparsity": sp,
            "actual_sparsity": actual_sp,
            "val_acc": val_r["acc"],
            "test_acc": test_r["acc"],
            "val_loss": val_r["loss"],
            "test_loss": test_r["loss"],
            "val_drop": val_drop,
        })
        print(f"  Sparsity {sp*100:5.1f}% (actual {actual_sp*100:.1f}%): "
              f"val={val_r['acc']:.2%}  test={test_r['acc']:.2%}  drop={val_drop:+.2%}")
        del m

    # Plot magnitude curve
    fig, ax = plt.subplots(figsize=(10, 6))
    sps = [r["actual_sparsity"] * 100 for r in mag_results]
    val_accs = [r["val_acc"] * 100 for r in mag_results]
    test_accs = [r["test_acc"] * 100 for r in mag_results]
    ax.plot([0] + sps, [baseline_val["acc"] * 100] + val_accs, "o-", label="Val acc", color="#e74c3c", linewidth=2)
    ax.plot([0] + sps, [baseline_test["acc"] * 100] + test_accs, "s--", label="Test acc", color="#2ecc71", linewidth=2)
    ax.axhline(baseline_val["acc"] * 100, color="#e74c3c", linestyle=":", alpha=0.4, label=f"Val baseline ({baseline_val['acc']*100:.1f}%)")
    ax.axhline(baseline_val["acc"] * 100 - 2.0, color="gray", linestyle="--", alpha=0.5, label="2% drop threshold")
    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("MicroTransformer Magnitude Pruning: Accuracy vs Sparsity", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 100)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "magnitude_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved magnitude_curve.png")

    # Find break point (where val drops > 5%)
    break_sp = None
    for r in mag_results:
        if r["val_drop"] > 0.05:
            break_sp = r["target_sparsity"]
            break
    if break_sp:
        print(f"Break point (>5% val drop): ~{break_sp*100:.0f}% sparsity")
    else:
        print("Model is very robust -- no break point found up to 95%!")

    # ── 3. Sensitivity-aware pruning ──
    print("\n" + "=" * 60)
    print("STEP 3: Sensitivity-aware pruning")
    print("=" * 60)

    # Prepare a sensitivity evaluation batch (4 batches ~ 1024 samples)
    sens_batches_X, sens_batches_y = [], []
    for i, (X, y) in enumerate(val_ld):
        sens_batches_X.append(X)
        sens_batches_y.append(y)
        if i >= 3:
            break
    sens_X = torch.cat(sens_batches_X).to(device)
    sens_y = torch.cat(sens_batches_y).to(device)
    print(f"Sensitivity eval batch: {sens_X.shape[0]} samples")

    def eval_on_batch(model, X, y):
        """Quick accuracy on a batch."""
        model.eval()
        with torch.no_grad():
            logits = model(X)
            acc = (logits.argmax(1) == y).float().mean().item()
            loss = criterion(logits, y).item()
        return acc, loss

    # Reload fresh model
    model = load_model().to(device)
    base_acc_batch, base_loss_batch = eval_on_batch(model, sens_X, sens_y)
    print(f"Batch baseline: acc={base_acc_batch:.4f}, loss={base_loss_batch:.4f}")

    # Compute per-weight sensitivity: for each weight, temporarily zero it and measure loss increase
    print("Computing per-weight sensitivity scores...")
    sensitivity_scores = {}  # (layer_name, flat_idx) -> delta_loss

    total_weights = sum(p.numel() for name, p in model.named_parameters() if name in PRUNABLE_LAYERS)
    processed = 0

    for name, p in model.named_parameters():
        if name not in PRUNABLE_LAYERS:
            continue
        flat = p.data.flatten()
        layer_sensitivities = []
        for i in range(flat.numel()):
            val_orig = flat[i].item()
            if val_orig == 0.0:
                # Already zero, sensitivity = 0
                layer_sensitivities.append(0.0)
                continue
            # Zero out this weight
            flat[i] = 0.0
            acc_now, loss_now = eval_on_batch(model, sens_X, sens_y)
            # Restore
            flat[i] = val_orig
            delta_loss = loss_now - base_loss_batch
            layer_sensitivities.append(delta_loss)

        sensitivity_scores[name] = layer_sensitivities
        processed += len(layer_sensitivities)
        short = SHORT_NAMES.get(name, name)
        avg_sens = np.mean([abs(s) for s in layer_sensitivities])
        max_sens = max([abs(s) for s in layer_sensitivities])
        print(f"  {short:15s}: {len(layer_sensitivities):5d} weights, "
              f"avg_sens={avg_sens:.6f}, max_sens={max_sens:.6f}")

    # Save sensitivity results
    sens_results = {}
    for name, scores in sensitivity_scores.items():
        short = SHORT_NAMES.get(name, name)
        scores_arr = np.array(scores)
        nonzero_scores = scores_arr[scores_arr != 0]
        sens_results[short] = {
            "full_name": name,
            "n_weights": len(scores),
            "avg_sensitivity": float(np.mean(np.abs(scores))),
            "max_sensitivity": float(np.max(np.abs(scores))),
            "median_sensitivity": float(np.median(np.abs(nonzero_scores))) if len(nonzero_scores) > 0 else 0.0,
            "p90_sensitivity": float(np.percentile(np.abs(nonzero_scores), 90)) if len(nonzero_scores) > 0 else 0.0,
        }

    with open(OUT_DIR / "sensitivity_results.json", "w") as f:
        json.dump(sens_results, f, indent=2)
    print(f"\nSaved sensitivity_results.json")

    # Now do the actual sensitivity-aware pruning:
    # Sort ALL weights by sensitivity (ascending), prune least sensitive first
    # Stop when removing next weight would cause >2% accuracy drop on full val set
    print("\nPruning by ascending sensitivity...")

    # Build sorted list of (layer_name, flat_idx, sensitivity, magnitude)
    all_weights = []
    for name, p in model.named_parameters():
        if name not in PRUNABLE_LAYERS:
            continue
        flat = p.data.flatten()
        scores = sensitivity_scores[name]
        for i in range(flat.numel()):
            if flat[i].item() != 0.0:  # only consider non-zero weights
                all_weights.append((name, i, scores[i], abs(flat[i].item())))

    # Sort by sensitivity (lowest first = least important)
    all_weights.sort(key=lambda x: x[2])

    ACC_THRESHOLD = 0.02  # 2% absolute accuracy drop allowed
    target_min_acc = baseline_val["acc"] - ACC_THRESHOLD

    print(f"Baseline val acc: {baseline_val['acc']:.4f}")
    print(f"Min acceptable val acc: {target_min_acc:.4f}")
    print(f"Total non-zero prunable weights: {len(all_weights)}")

    # Prune in chunks for efficiency, then verify on full val set periodically
    CHUNK_SIZE = 50
    pruned_count = 0
    pruned_names = []  # track what was pruned for undo

    model_backup = copy.deepcopy(model.state_dict())

    chunk_idx = 0
    while chunk_idx < len(all_weights):
        chunk_end = min(chunk_idx + CHUNK_SIZE, len(all_weights))
        chunk = all_weights[chunk_idx:chunk_end]

        # Prune this chunk
        for (layer_name, flat_idx, sens, mag) in chunk:
            p = dict(model.named_parameters())[layer_name]
            p.data.flatten()[flat_idx] = 0.0

        # Check accuracy on full val set
        val_r = evaluate(model, val_ld, criterion, device)
        sp = overall_sparsity(model)

        if val_r["acc"] < target_min_acc:
            # Undo this chunk
            model.load_state_dict(copy.deepcopy(model_backup))
            # Try pruning one by one from this chunk
            for (layer_name, flat_idx, sens, mag) in chunk:
                p = dict(model.named_parameters())[layer_name]
                orig_val = p.data.flatten()[flat_idx].item()
                if orig_val == 0.0:
                    continue
                p.data.flatten()[flat_idx] = 0.0
                val_r2 = evaluate(model, val_ld, criterion, device)
                if val_r2["acc"] < target_min_acc:
                    # Undo this one
                    p.data.flatten()[flat_idx] = orig_val
                else:
                    pruned_count += 1
                    model_backup = copy.deepcopy(model.state_dict())

            # Done -- we've hit the wall
            sp = overall_sparsity(model)
            val_r = evaluate(model, val_ld, criterion, device)
            print(f"  Hit threshold at chunk {chunk_idx//CHUNK_SIZE}. "
                  f"Pruned {pruned_count} weights. "
                  f"Sparsity: {sp*100:.1f}%, val={val_r['acc']:.2%}")
            break
        else:
            pruned_count += len(chunk)
            model_backup = copy.deepcopy(model.state_dict())
            if (chunk_idx // CHUNK_SIZE) % 10 == 0 or chunk_end >= len(all_weights):
                print(f"  Chunk {chunk_idx//CHUNK_SIZE:3d}: pruned {pruned_count:5d}/{len(all_weights)}, "
                      f"sparsity={sp*100:.1f}%, val={val_r['acc']:.2%}")

        chunk_idx = chunk_end

    # ── 4. Final evaluation and per-layer sparsity ──
    print("\n" + "=" * 60)
    print("STEP 4: Final results")
    print("=" * 60)

    final_val = evaluate(model, val_ld, criterion, device)
    final_test = evaluate(model, test_ld, criterion, device)
    final_sp = overall_sparsity(model)
    layer_sp = per_layer_sparsity(model)

    print(f"Final sparsity: {final_sp*100:.1f}%")
    print(f"Final val:  {final_val['acc']:.2%}  (loss={final_val['loss']:.4f})")
    print(f"Final test: {final_test['acc']:.2%}  (loss={final_test['loss']:.4f})")
    print(f"\nPer-layer sparsity:")
    for name in PRUNABLE_LAYERS:
        short = SHORT_NAMES.get(name, name)
        sp_l = layer_sp[name]
        p = dict(model.named_parameters())[name]
        zeros = (p.data == 0).sum().item()
        total = p.numel()
        print(f"  {short:15s}: {sp_l*100:5.1f}%  ({zeros}/{total} zeros)")

    # Count non-prunable params (pos_enc + layernorm)
    non_prunable = n_params - n_prunable
    active_prunable = n_prunable - int(final_sp * n_prunable)
    total_active = active_prunable + non_prunable
    print(f"\nActive weights: {total_active:,} / {n_params:,} total")
    print(f"  Prunable active: {active_prunable:,} / {n_prunable:,}")
    print(f"  Non-prunable (pos_enc, layernorm): {non_prunable:,}")

    # ── 5. Save checkpoint ──
    torch.save(model.state_dict(), OUT_DIR / "checkpoint_pruned.pt")
    print(f"\nSaved checkpoint_pruned.pt")

    # ── Save summary ──
    summary_lines = [
        "# MicroTransformer Pruning Results (FI-2010)",
        "",
        "## Model",
        f"- Architecture: 1-layer, 1-head Transformer, d_model=32, dim_ff=128, no bias",
        f"- Total parameters: {n_params:,}",
        f"- Prunable parameters: {n_prunable:,} (excludes pos_enc + LayerNorm)",
        "",
        "## Baseline (dense model)",
        f"- Val accuracy:  {baseline_val['acc']:.2%}",
        f"- Test accuracy: {baseline_test['acc']:.2%}",
        "",
        "## Magnitude Pruning Curve",
        "",
        "| Sparsity | Val Acc | Test Acc | Val Drop |",
        "|----------|---------|----------|----------|",
        f"| 0% (dense) | {baseline_val['acc']:.2%} | {baseline_test['acc']:.2%} | +0.00% |",
    ]
    for r in mag_results:
        summary_lines.append(
            f"| {r['actual_sparsity']*100:.0f}% | {r['val_acc']:.2%} | {r['test_acc']:.2%} | {r['val_drop']:+.2%} |"
        )

    if break_sp:
        summary_lines.append(f"\nBreak point (>5% val drop): ~{break_sp*100:.0f}% sparsity")
    else:
        summary_lines.append("\nNo break point found -- model is very robust to pruning!")

    summary_lines += [
        "",
        "## Sensitivity-Aware Pruning",
        "",
        f"Threshold: {ACC_THRESHOLD*100:.0f}% absolute val accuracy drop allowed.",
        "",
        "### Per-Layer Sensitivity (avg |delta_loss| when zeroing each weight):",
        "",
        "| Layer | Weights | Avg Sensitivity | Max Sensitivity |",
        "|-------|---------|-----------------|-----------------|",
    ]
    for name in PRUNABLE_LAYERS:
        short = SHORT_NAMES.get(name, name)
        sr = sens_results[short]
        summary_lines.append(
            f"| {short} | {sr['n_weights']} | {sr['avg_sensitivity']:.6f} | {sr['max_sensitivity']:.6f} |"
        )

    summary_lines += [
        "",
        "### Final Pruned Model",
        "",
        f"- Overall sparsity (prunable): {final_sp*100:.1f}%",
        f"- Val accuracy:  {final_val['acc']:.2%}  (baseline: {baseline_val['acc']:.2%})",
        f"- Test accuracy: {final_test['acc']:.2%}  (baseline: {baseline_test['acc']:.2%})",
        f"- Val drop: {(baseline_val['acc'] - final_val['acc'])*100:+.2f}pp",
        f"- Test drop: {(baseline_test['acc'] - final_test['acc'])*100:+.2f}pp",
        "",
        "### Per-Layer Sparsity:",
        "",
        "| Layer | Sparsity | Zeros/Total |",
        "|-------|----------|-------------|",
    ]
    for name in PRUNABLE_LAYERS:
        short = SHORT_NAMES.get(name, name)
        sp_l = layer_sp[name]
        p = dict(model.named_parameters())[name]
        zeros = (p.data == 0).sum().item()
        total = p.numel()
        summary_lines.append(f"| {short} | {sp_l*100:.1f}% | {zeros}/{total} |")

    summary_lines += [
        "",
        f"### Active weights: {total_active:,} / {n_params:,} ({total_active/n_params*100:.1f}%)",
        f"- Prunable active: {active_prunable:,} / {n_prunable:,}",
        f"- Non-prunable (pos_enc, LayerNorm): {non_prunable:,}",
        "",
        "## Files",
        "- `magnitude_curve.png` -- accuracy vs sparsity plot",
        "- `sensitivity_results.json` -- per-layer sensitivity statistics",
        "- `checkpoint_pruned.pt` -- final pruned model state dict",
        "- `pruning_experiment.py` -- this experiment script (reproducible)",
        "",
    ]

    with open(OUT_DIR / "summary.md", "w") as f:
        f.write("\n".join(summary_lines))
    print(f"Saved summary.md")
    print("\nDone!")
