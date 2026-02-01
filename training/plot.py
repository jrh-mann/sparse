from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_dashboard(log_path: Path, out_path: Path = None, config_info: str = ""):
    """Read training_log.csv and produce a 2x3 dashboard PNG."""
    if out_path is None:
        out_path = log_path.parent / "dashboard.png"

    df = pd.read_csv(log_path)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"Training Dashboard  |  {config_info}", fontsize=12, y=0.98)

    # --- Top-left: Loss curves ---
    ax = axes[0, 0]
    ax.plot(df["epoch"], df["train_loss"], label="train", color="tab:blue")
    ax.plot(df["epoch"], df["val_loss"], label="val", color="tab:orange")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    tl, vl = df["train_loss"].iloc[-1], df["val_loss"].iloc[-1]
    ax.set_title(f"Loss: train={tl:.4f}, val={vl:.4f}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Top-middle: Accuracy curves ---
    ax = axes[0, 1]
    ax.plot(df["epoch"], df["train_acc"], label="train", color="tab:blue")
    ax.plot(df["epoch"], df["val_acc"], label="val", color="tab:orange")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="chance")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ta, va = df["train_acc"].iloc[-1], df["val_acc"].iloc[-1]
    ax.set_title(f"Acc: train={ta:.1%}, val={va:.1%}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Top-right: Learning rate ---
    ax = axes[0, 2]
    if "lr" in df.columns:
        ax.plot(df["epoch"], df["lr"], color="tab:green")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title(f"LR: {df['lr'].iloc[-1]:.2e}")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No LR data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Learning Rate")

    # --- Bottom-left: Overfit gap ---
    ax = axes[1, 0]
    gap = df["train_acc"] - df["val_acc"]
    ax.plot(df["epoch"], gap, color="tab:red")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.axhspan(0.05, max(gap.max(), 0.06), color="red", alpha=0.1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Acc - Val Acc")
    ax.set_title(f"Overfit gap: {gap.iloc[-1]:.1%}")
    ax.grid(True, alpha=0.3)

    # --- Bottom-middle: Weight norms ---
    ax = axes[1, 1]
    norm_cols = [c for c in df.columns if c.startswith("norm_")]
    for col in norm_cols:
        label = col.replace("norm_", "")
        ax.plot(df["epoch"], df[col], label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Frobenius Norm")
    ax.set_title("Weight Norms")
    if norm_cols:
        ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # --- Bottom-right: Config info / param count ---
    ax = axes[1, 2]
    ax.axis("off")
    info_lines = config_info.split(" | ") if config_info else ["No config info"]
    text = "\n".join(info_lines)
    if len(df) > 0:
        best_val = df["val_acc"].max()
        best_ep = df.loc[df["val_acc"].idxmax(), "epoch"]
        text += f"\n\nBest val acc: {best_val:.1%} @ epoch {best_ep}"
    ax.text(0.1, 0.5, text, ha="left", va="center", transform=ax.transAxes,
            fontsize=10, fontfamily="monospace")
    ax.set_title("Run Info")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_sweep_comparison(run_dirs: list, out_path: Path):
    """Compare multiple runs: val loss and val acc vs param count."""
    records = []
    for d in run_dirs:
        log_path = Path(d) / "training_log.csv"
        config_path = Path(d) / "config.json"
        if not log_path.exists():
            continue
        import json
        with open(config_path) as f:
            cfg = json.load(f)
        df = pd.read_csv(log_path)
        records.append({
            "run": Path(d).name,
            "hidden_dim": cfg.get("hidden_dim", "?"),
            "n_layers": cfg.get("n_layers", "?"),
            "best_val_loss": df["val_loss"].min(),
            "best_val_acc": df["val_acc"].max(),
            "final_val_acc": df["val_acc"].iloc[-1],
        })

    if not records:
        return

    rdf = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.bar(rdf["run"], rdf["best_val_loss"], color="tab:blue")
    ax.set_ylabel("Best Val Loss")
    ax.set_title("Val Loss by Run")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1]
    ax.bar(rdf["run"], rdf["best_val_acc"], color="tab:orange")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylabel("Best Val Accuracy")
    ax.set_title("Val Accuracy by Run")
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
