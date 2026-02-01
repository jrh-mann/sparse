"""Live dashboard for sparsification runs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def plot_sparsify_dashboard(log_path: Path, out_path: Path = None, config_info: str = ""):
    if out_path is None:
        out_path = log_path.parent / "dashboard.png"

    df = pd.read_csv(log_path)
    if len(df) == 0:
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Sparsification Dashboard  |  {config_info}", fontsize=12, y=0.98)

    # Color by phase
    pruning = df[df["phase"] == "pruning"]
    recovery = df[df["phase"] == "recovery"]

    # --- Top-left: Loss curves ---
    ax = axes[0, 0]
    ax.plot(df["epoch"], df["train_loss"], label="train", color="tab:blue", alpha=0.7)
    ax.plot(df["epoch"], df["val_loss"], label="val", color="tab:orange", alpha=0.7)
    if len(pruning) > 0 and len(recovery) > 0:
        boundary = recovery["epoch"].iloc[0]
        ax.axvline(boundary, color="red", linestyle="--", alpha=0.4, label="pruning done")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    tl, vl = df["train_loss"].iloc[-1], df["val_loss"].iloc[-1]
    ax.set_title(f"Loss: train={tl:.4f}, val={vl:.4f}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Top-middle: Accuracy curves ---
    ax = axes[0, 1]
    ax.plot(df["epoch"], df["train_acc"], label="train", color="tab:blue", alpha=0.7)
    ax.plot(df["epoch"], df["val_acc"], label="val", color="tab:orange", alpha=0.7)
    if "test_acc" in df.columns:
        ax.plot(df["epoch"], df["test_acc"], label="test", color="tab:green", alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.3)
    if len(pruning) > 0 and len(recovery) > 0:
        boundary = recovery["epoch"].iloc[0]
        ax.axvline(boundary, color="red", linestyle="--", alpha=0.4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ta, va = df["train_acc"].iloc[-1], df["val_acc"].iloc[-1]
    te_str = ""
    if "test_acc" in df.columns:
        te_str = f", test={df['test_acc'].iloc[-1]:.1%}"
    ax.set_title(f"Acc: train={ta:.1%}, val={va:.1%}{te_str}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Top-right: Sparsity over time ---
    ax = axes[0, 2]
    ax.plot(df["epoch"], df["sparsity"] * 100, color="tab:red", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparsity (%)")
    sp = df["sparsity"].iloc[-1]
    na = int(df["n_active"].iloc[-1])
    nt = int(df["n_total"].iloc[-1])
    ax.set_title(f"Sparsity: {sp:.1%} ({na}/{nt} active)")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)

    # --- Bottom-left: Accuracy vs Sparsity ---
    ax = axes[1, 0]
    ax.plot(df["sparsity"] * 100, df["val_acc"], "o-", markersize=2,
            color="tab:orange", label="val")
    ax.plot(df["sparsity"] * 100, df["train_acc"], "o-", markersize=2,
            color="tab:blue", alpha=0.5, label="train")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Sparsity")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Bottom-middle: Per-layer sparsity ---
    ax = axes[1, 1]
    sparsity_cols = [c for c in df.columns if c.startswith("sparsity_") and c != "sparsity"]
    for col in sparsity_cols:
        label = col.replace("sparsity_", "")
        ax.plot(df["epoch"], df[col] * 100, label=label, alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Layer Sparsity (%)")
    ax.set_title("Per-Layer Sparsity")
    if sparsity_cols:
        ax.legend(fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Bottom-right: Info panel ---
    ax = axes[1, 2]
    ax.axis("off")
    best_va = df["val_acc"].max()
    best_ep = df.loc[df["val_acc"].idxmax(), "epoch"]
    baseline_va = df["val_acc"].iloc[0] if len(df) > 0 else 0

    info = [
        f"Baseline val acc:  {baseline_va:.1%}",
        f"Best val acc:      {best_va:.1%} (epoch {best_ep})",
        f"Current val acc:   {va:.1%}",
        f"",
        f"Current sparsity:  {sp:.1%}",
        f"Active weights:    {na}/{nt}",
        f"",
        f"Epochs:            {int(df['epoch'].iloc[-1])}",
    ]
    if len(recovery) > 0:
        info.append(f"Recovery started:  epoch {int(recovery['epoch'].iloc[0])}")
        info.append(f"Recovery epochs:   {len(recovery)}")

    ax.text(0.05, 0.5, "\n".join(info), ha="left", va="center",
            transform=ax.transAxes, fontsize=10, fontfamily="monospace")
    ax.set_title("Run Info")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
