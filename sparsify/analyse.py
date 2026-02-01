"""
Analyse a model's weight structure: magnitudes, sparsity, distribution.
Works on any nn.Module. Prints summary and per-layer breakdown.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyse(model: nn.Module, out_dir: Path = None, threshold: float = 0.01):
    """
    Print and plot weight analysis for a model.

    Args:
        model: the model to analyse
        out_dir: if provided, save plots here
        threshold: weights with |w| < threshold counted as "near-zero"
    """
    all_weights = []
    layer_stats = []

    for name, param in model.named_parameters():
        w = param.data.cpu().numpy().flatten()
        all_weights.append(w)

        n = len(w)
        n_zero = int((np.abs(w) == 0).sum())
        n_near_zero = int((np.abs(w) < threshold).sum())
        magnitudes = np.abs(w)

        stats = {
            "name": name,
            "shape": tuple(param.shape),
            "n_params": n,
            "n_exact_zero": n_zero,
            "pct_exact_zero": n_zero / n * 100,
            "n_near_zero": n_near_zero,
            "pct_near_zero": n_near_zero / n * 100,
            "mean_mag": float(magnitudes.mean()),
            "median_mag": float(np.median(magnitudes)),
            "std_mag": float(magnitudes.std()),
            "max_mag": float(magnitudes.max()),
            "min_mag": float(magnitudes.min()),
            "q25_mag": float(np.percentile(magnitudes, 25)),
            "q75_mag": float(np.percentile(magnitudes, 75)),
        }
        layer_stats.append(stats)

    all_w = np.concatenate(all_weights)
    all_mag = np.abs(all_w)
    total = len(all_w)
    total_zero = int((all_mag == 0).sum())
    total_near_zero = int((all_mag < threshold).sum())

    # --- Print summary ---
    print("=" * 70)
    print("MODEL WEIGHT ANALYSIS")
    print("=" * 70)
    print(f"Total parameters:    {total}")
    print(f"Exact zeros:         {total_zero} ({total_zero/total*100:.1f}%)")
    print(f"Near-zero (<{threshold}):  {total_near_zero} ({total_near_zero/total*100:.1f}%)")
    print(f"")
    print(f"Magnitude stats (all weights):")
    print(f"  Mean:   {all_mag.mean():.6f}")
    print(f"  Median: {np.median(all_mag):.6f}")
    print(f"  Std:    {all_mag.std():.6f}")
    print(f"  Min:    {all_mag.min():.6f}")
    print(f"  Max:    {all_mag.max():.6f}")
    print(f"  Q25:    {np.percentile(all_mag, 25):.6f}")
    print(f"  Q75:    {np.percentile(all_mag, 75):.6f}")

    print(f"\n{'='*70}")
    print("PER-LAYER BREAKDOWN")
    print(f"{'='*70}")
    print(f"{'Layer':<30} {'Shape':<15} {'Params':>6} {'Zero%':>6} "
          f"{'<{:.0e}%'.format(threshold):>8} {'Mean|w|':>8} {'Max|w|':>8}")
    print("-" * 90)
    for s in layer_stats:
        print(f"{s['name']:<30} {str(s['shape']):<15} {s['n_params']:>6} "
              f"{s['pct_exact_zero']:>5.1f}% {s['pct_near_zero']:>7.1f}% "
              f"{s['mean_mag']:>8.5f} {s['max_mag']:>8.5f}")

    # --- Magnitude distribution table ---
    print(f"\nMAGNITUDE DISTRIBUTION (all {total} weights):")
    buckets = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, float("inf")]
    for i in range(len(buckets) - 1):
        lo, hi = buckets[i], buckets[i + 1]
        count = int(((all_mag >= lo) & (all_mag < hi)).sum())
        bar = "#" * int(count / total * 50)
        hi_str = f"{hi}" if hi != float("inf") else "inf"
        print(f"  [{lo:.3f}, {hi_str:>5}) : {count:>4} ({count/total*100:>5.1f}%) {bar}")

    # --- Plots ---
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle("Weight Analysis", fontsize=13)

        # Overall histogram
        ax = axes[0, 0]
        ax.hist(all_w, bins=80, color="tab:blue", alpha=0.7, edgecolor="none")
        ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(threshold, color="red", linestyle="--", alpha=0.5)
        ax.axvline(-threshold, color="red", linestyle="--", alpha=0.5)
        ax.set_title(f"Weight Distribution (all {total})")
        ax.set_xlabel("Weight value")

        # Magnitude histogram (log scale)
        ax = axes[0, 1]
        log_mag = np.log10(all_mag + 1e-10)
        ax.hist(log_mag, bins=80, color="tab:orange", alpha=0.7, edgecolor="none")
        ax.axvline(np.log10(threshold), color="red", linestyle="--", alpha=0.5,
                    label=f"threshold={threshold}")
        ax.set_title("Log10 Magnitude Distribution")
        ax.set_xlabel("log10(|weight|)")
        ax.legend(fontsize=8)

        # Per-layer mean magnitude bar chart
        ax = axes[0, 2]
        names = [s["name"].replace("rnn.", "").replace("output.", "out.") for s in layer_stats]
        means = [s["mean_mag"] for s in layer_stats]
        ax.barh(names, means, color="tab:green")
        ax.set_xlabel("Mean |weight|")
        ax.set_title("Mean Magnitude by Layer")

        # Per-layer histograms (overlay)
        ax = axes[1, 0]
        for s, w in zip(layer_stats, all_weights):
            label = s["name"].replace("rnn.", "").replace("output.", "out.")
            ax.hist(w, bins=50, alpha=0.4, label=label)
        ax.set_title("Per-Layer Weight Distributions")
        ax.legend(fontsize=7)
        ax.set_xlabel("Weight value")

        # Sorted magnitude plot
        ax = axes[1, 1]
        sorted_mag = np.sort(all_mag)
        ax.plot(sorted_mag, color="tab:blue")
        ax.axhline(threshold, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Weight index (sorted)")
        ax.set_ylabel("|weight|")
        ax.set_title("Sorted Magnitudes")
        ax.grid(True, alpha=0.3)

        # Per-layer sparsity at various thresholds
        ax = axes[1, 2]
        thresholds = [0.001, 0.005, 0.01, 0.05, 0.1]
        for s, w_arr in zip(layer_stats, all_weights):
            label = s["name"].replace("rnn.", "").replace("output.", "out.")
            pcts = [((np.abs(w_arr) < t).sum() / len(w_arr)) * 100 for t in thresholds]
            ax.plot(thresholds, pcts, "o-", label=label, markersize=3)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("% weights below threshold")
        ax.set_title("Sparsity at Different Thresholds")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "weight_analysis.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"\nPlots saved: {out_dir / 'weight_analysis.png'}")

    return {"layer_stats": layer_stats, "total": total,
            "total_zero": total_zero, "total_near_zero": total_near_zero}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
    from config import Config
    from model import MicroRNN

    checkpoint = sys.argv[1] if len(sys.argv) > 1 else None

    config = Config(
        hidden_dim=16, n_layers=1, bias=False,
        features=["rv_5", "rv_10", "rv_30", "rv_60", "spread", "volume_norm", "abs_ret_1", "ret_1"],
    )
    model = MicroRNN(config)

    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        print(f"Loaded: {checkpoint}\n")

    analyse(model, out_dir=Path("sparsify/analysis"))
