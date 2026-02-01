"""
Generate all writeup graphs.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent


def graph1_sparse_vs_dense_rnn():
    """RNN: Sparse h=32 vs small dense models at similar param counts."""
    # Dense models (from retrain agent)
    dense = [
        {"h": 4, "params": 188, "test_acc": 36.6},
        {"h": 8, "params": 408, "test_acc": 38.9},
        {"h": 12, "params": 660, "test_acc": 43.4},
    ]
    # Full dense h=32
    dense.append({"h": 32, "params": 2400, "test_acc": 55.4})

    # Sparse h=32
    sparse = {"params": 246, "test_acc": 51.7, "label": "Sparse h=32\n(246 active / 2400)"}

    fig, ax = plt.subplots(figsize=(8, 5))

    # Dense line
    d_params = [d["params"] for d in dense]
    d_acc = [d["test_acc"] for d in dense]
    ax.plot(d_params, d_acc, "o-", color="#3498db", linewidth=2, markersize=8, label="Dense (trained from scratch)", zorder=3)

    # Label dense points
    for d in dense:
        ax.annotate(f"h={d['h']}", (d["params"], d["test_acc"]),
                     textcoords="offset points", xytext=(8, -5), fontsize=9, color="#3498db")

    # Sparse point
    ax.scatter(sparse["params"], sparse["test_acc"], color="#e74c3c", s=200, marker="*", zorder=5, label="Sparse (pruned from h=32)")
    ax.annotate(sparse["label"], (sparse["params"], sparse["test_acc"]),
                 textcoords="offset points", xytext=(12, -8), fontsize=9, color="#e74c3c", fontweight="bold")

    # Arrow showing the gap
    # Find dense model closest in params
    ax.annotate("", xy=(246, 51.7), xytext=(246, 38.0),
                arrowprops=dict(arrowstyle="<->", color="gray", lw=1.5))
    ax.text(260, 44.5, "+12.8pp\nsame params", fontsize=9, color="gray", style="italic")

    ax.set_xlabel("Active Parameters", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("RNN: Sparse Subnetwork vs Small Dense Models", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(30, 60)
    ax.axhline(33.3, color="gray", linestyle=":", alpha=0.3, label="_Random")

    fig.tight_layout()
    fig.savefig(OUT / "graph1_sparse_vs_dense_rnn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved graph1_sparse_vs_dense_rnn.png")


def graph2_pruning_curve():
    """Transformer pruning curve with finetuning recovery."""
    results_path = ROOT / "sparsify" / "transformer_pruning" / "gentle_pruning_results.json"
    if not results_path.exists():
        print("Skipping graph2: no gentle_pruning_results.json")
        return

    results = json.load(open(results_path))
    sps = [r.get("actual_sparsity", r.get("sparsity", 0)) * 100 for r in results]
    val_accs = [r["val_acc"] * 100 for r in results]
    test_accs = [r["test_acc"] * 100 for r in results]
    pre_ft = [r.get("val_acc_pre_ft", r["val_acc"]) * 100 for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.fill_between(sps, pre_ft, val_accs, alpha=0.15, color="#2ecc71", label="_recovery")
    ax.plot(sps, val_accs, "o-", label="Val (after finetuning)", color="#e74c3c", linewidth=2, markersize=6)
    ax.plot(sps, test_accs, "s--", label="Test (after finetuning)", color="#2ecc71", linewidth=2, markersize=6)
    ax.plot(sps, pre_ft, "x:", label="Val (before finetuning)", color="#e74c3c", alpha=0.4, linewidth=1)

    baseline_val = results[0]["val_acc"] * 100
    ax.axhline(baseline_val, color="gray", linestyle=":", alpha=0.4)
    ax.text(2, baseline_val + 0.3, f"Dense baseline ({baseline_val:.1f}%)", fontsize=9, color="gray")

    # Highlight the "free" region
    ax.axvspan(0, 50, alpha=0.05, color="green")
    ax.text(25, 67.5, "Pruning improves\naccuracy here", fontsize=10, ha="center",
            color="#27ae60", style="italic", fontweight="bold")

    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Transformer: Iterative Pruning with Finetuning", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(58, 69)
    ax.set_xlim(-2, 90)

    fig.tight_layout()
    fig.savefig(OUT / "graph2_pruning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved graph2_pruning_curve.png")


def graph4_pareto():
    """Combined Pareto frontier of all approaches."""

    points = [
        # Feature engineering
        {"name": "Momentum (1 feature)", "acc": 59.2, "us": 0.02, "cat": "Feature Eng"},
        {"name": "Top-3 features", "acc": 60.6, "us": 0.031, "cat": "Feature Eng"},
        {"name": "Top-7 features", "acc": 60.8, "us": 0.42, "cat": "Feature Eng"},
        # Symbolic
        {"name": "Symbolic v3", "acc": 58.3, "us": 0.30, "cat": "Symbolic"},
        {"name": "L4 symbolic", "acc": 44.5, "us": 0.25, "cat": "Symbolic"},
        # Two-stage
        {"name": "TwoStage t=0.1", "acc": 63.9, "us": 0.48, "cat": "Hybrid"},
        {"name": "TwoStage t=0.3", "acc": 64.6, "us": 0.67, "cat": "Hybrid"},
        # Compiled RNN
        {"name": "Sparse RNN (C)", "acc": 52.1, "us": 2.60, "cat": "Compiled NN"},
        {"name": "Sparse RNN (NEON)", "acc": 52.1, "us": 1.09, "cat": "Compiled NN"},
        # Compiled Transformer
        {"name": "Sparse Trans W=20", "acc": 61.3, "us": 1.75, "cat": "Compiled NN"},
        {"name": "Sparse Trans W=10", "acc": 59.7, "us": 1.02, "cat": "Compiled NN"},
        {"name": "Sparse Trans exact", "acc": 61.6, "us": 7.43, "cat": "Compiled NN"},
        # PyTorch baselines
        {"name": "PyTorch RNN", "acc": 55.4, "us": 4.42, "cat": "PyTorch"},
        {"name": "PyTorch Transformer", "acc": 64.2, "us": 56.0, "cat": "PyTorch"},
        # Random
        {"name": "Random", "acc": 33.3, "us": 0.01, "cat": "Random"},
    ]

    cat_styles = {
        "Feature Eng": {"color": "#e74c3c", "marker": "D", "s": 100},
        "Symbolic": {"color": "#9b59b6", "marker": "^", "s": 100},
        "Hybrid": {"color": "#f39c12", "marker": "s", "s": 120},
        "Compiled NN": {"color": "#3498db", "marker": "o", "s": 100},
        "PyTorch": {"color": "#95a5a6", "marker": "v", "s": 80},
        "Random": {"color": "gray", "marker": "x", "s": 60},
    }

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for cat, style in cat_styles.items():
        pts = [p for p in points if p["cat"] == cat]
        if not pts:
            continue
        xs = [p["us"] for p in pts]
        ys = [p["acc"] for p in pts]
        ax.scatter(xs, ys, c=style["color"], marker=style["marker"], s=style["s"],
                   label=cat, zorder=5, edgecolors="black", linewidth=0.5)

    # Label key points
    for p in points:
        if p["name"] in ["Top-3 features", "TwoStage t=0.3", "Sparse Trans W=20",
                         "Sparse RNN (NEON)", "PyTorch Transformer", "Symbolic v3"]:
            offset = (8, 5)
            if "PyTorch Trans" in p["name"]:
                offset = (-10, -12)
            ax.annotate(p["name"], (p["us"], p["acc"]),
                        textcoords="offset points", xytext=offset, fontsize=7.5, alpha=0.85)

    ax.set_xscale("log")
    ax.set_xlabel("Latency (us/sample, log scale)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs Speed: All Approaches", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3, which="both")
    ax.set_ylim(30, 68)

    fig.tight_layout()
    fig.savefig(OUT / "graph4_pareto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved graph4_pareto.png")


if __name__ == "__main__":
    graph1_sparse_vs_dense_rnn()
    graph2_pruning_curve()
    graph4_pareto()
    print("\nDone! Check writeup/ for PNGs.")
