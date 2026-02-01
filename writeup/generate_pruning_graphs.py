"""
Generate sparsity vs accuracy graphs from pruning results.

Reads all_results.json and per-model CSVs to create:
  1. Sparsity vs Test Accuracy for all models (main graph)
  2. Sparsity vs Val Accuracy with pre/post finetuning comparison
  3. Per-layer sparsity distribution for each model
  4. Recovery (finetuning gain) vs sparsity

Outputs:
  writeup/pruning_results/sparsity_vs_accuracy.png
  writeup/pruning_results/recovery_analysis.png
  writeup/pruning_results/layer_sparsity.png
"""
import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "writeup" / "pruning_results"


def load_results():
    with open(RESULTS_DIR / "all_results.json") as f:
        return json.load(f)


def load_csv(tag):
    rows = []
    csv_path = RESULTS_DIR / f"{tag}.csv"
    if not csv_path.exists():
        return rows
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def group_by_model(results):
    models = {}
    for r in results:
        tag = r["model"]
        if tag not in models:
            models[tag] = []
        models[tag].append(r)
    return models


def plot_sparsity_vs_accuracy(results):
    """Main graph: sparsity vs test accuracy for all models."""
    models = group_by_model(results)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Neural Network Pruning: Sparsity vs Accuracy", fontsize=14, fontweight="bold")

    # Colors
    rnn_colors = ["#e74c3c", "#c0392b", "#922b21"]
    trans_colors = ["#3498db", "#2980b9", "#1f618d"]

    rnn_models = sorted([t for t in models if t.startswith("rnn")], key=lambda x: int(x.split("h")[1]))
    trans_models = sorted([t for t in models if t.startswith("trans")], key=lambda x: int(x.split("d")[1]))

    # RNN subplot
    for i, tag in enumerate(rnn_models):
        data = models[tag]
        sps = [r["target_sparsity"] * 100 for r in data]
        test_accs = [r["test_acc"] * 100 for r in data]
        val_accs = [r["val_acc"] * 100 for r in data]
        ax1.plot(sps, test_accs, "o-", label=f"{tag} test", color=rnn_colors[i], linewidth=2, markersize=5)
        ax1.plot(sps, val_accs, "s--", label=f"{tag} val", color=rnn_colors[i], linewidth=1, alpha=0.5, markersize=3)
        # Mark baseline
        ax1.axhline(data[0]["test_acc"] * 100, color=rnn_colors[i], linestyle=":", alpha=0.3)

    ax1.set_xlabel("Sparsity (%)", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_title("RNN Models", fontsize=12)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-2, 92)

    # Transformer subplot
    for i, tag in enumerate(trans_models):
        data = models[tag]
        sps = [r["target_sparsity"] * 100 for r in data]
        test_accs = [r["test_acc"] * 100 for r in data]
        val_accs = [r["val_acc"] * 100 for r in data]
        ax2.plot(sps, test_accs, "o-", label=f"{tag} test", color=trans_colors[i], linewidth=2, markersize=5)
        ax2.plot(sps, val_accs, "s--", label=f"{tag} val", color=trans_colors[i], linewidth=1, alpha=0.5, markersize=3)
        ax2.axhline(data[0]["test_acc"] * 100, color=trans_colors[i], linestyle=":", alpha=0.3)

    ax2.set_xlabel("Sparsity (%)", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Transformer Models", fontsize=12)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-2, 92)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = RESULTS_DIR / "sparsity_vs_accuracy.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_recovery(results):
    """Recovery (finetuning gain) vs sparsity."""
    models = group_by_model(results)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Finetuning Recovery After Pruning", fontsize=14, fontweight="bold")

    colors = {
        "rnn_h8": "#e74c3c", "rnn_h16": "#c0392b", "rnn_h32": "#922b21",
        "trans_d8": "#3498db", "trans_d16": "#2980b9", "trans_d32": "#1f618d",
    }

    for tag, data in models.items():
        sps = []
        recoveries = []
        for r in data:
            if "recovery" in r:
                sps.append(r["target_sparsity"] * 100)
                recoveries.append(r["recovery"] * 100)
        if sps:
            ax.plot(sps, recoveries, "o-", label=tag, color=colors.get(tag, "gray"), linewidth=1.5, markersize=4)

    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Recovery (pp)", fontsize=12)
    ax.set_title("Accuracy gain from 3-epoch finetuning after each prune step")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    out_path = RESULTS_DIR / "recovery_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_all_models_combined(results):
    """Single combined graph with all models."""
    models = group_by_model(results)

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle("Sparsity vs Test Accuracy — All Models", fontsize=14, fontweight="bold")

    colors = {
        "rnn_h8": "#e74c3c", "rnn_h16": "#c0392b", "rnn_h32": "#922b21",
        "trans_d8": "#3498db", "trans_d16": "#2980b9", "trans_d32": "#1f618d",
    }
    markers = {
        "rnn_h8": "o", "rnn_h16": "s", "rnn_h32": "D",
        "trans_d8": "^", "trans_d16": "v", "trans_d32": "p",
    }

    for tag in ["rnn_h8", "rnn_h16", "rnn_h32", "trans_d8", "trans_d16", "trans_d32"]:
        if tag not in models:
            continue
        data = models[tag]
        sps = [r["target_sparsity"] * 100 for r in data]
        test_accs = [r["test_acc"] * 100 for r in data]
        params = data[0]["total_params"]
        ax.plot(sps, test_accs, f"{markers.get(tag, 'o')}-",
                label=f"{tag} ({params:,} params)", color=colors.get(tag, "gray"),
                linewidth=2, markersize=6)

    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 92)

    out_path = RESULTS_DIR / "all_models_sparsity.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    print("Loading results...")
    results = load_results()
    print(f"Loaded {len(results)} data points")

    plot_sparsity_vs_accuracy(results)
    plot_recovery(results)
    plot_all_models_combined(results)
    print("Done!")
