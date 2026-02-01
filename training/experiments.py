"""
Scaling law experiments: model size, features, data size.
Produces comparison plots and a summary CSV.
"""
import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config
from data import download_klines, prepare_data, FEATURES
from train import train


RUNS_DIR = Path("runs")
RESULTS_FILE = RUNS_DIR / "all_results.csv"


def run_experiment(config, df=None, label=None):
    """Run a single experiment, return results dict."""
    t0 = time.time()
    if df is not None:
        train_loader, val_loader, test_loader, balance = prepare_data(config, df=df)
        results = train(config, train_loader, val_loader, test_loader, balance)
    else:
        results = train(config)
    results["time_s"] = time.time() - t0
    results["label"] = label or config.run_name
    return results


def append_result(result, config):
    """Append one result row to the master CSV."""
    RUNS_DIR.mkdir(exist_ok=True)
    fieldnames = [
        "label", "run_name", "hidden_dim", "n_layers", "bias", "n_features",
        "features", "n_params", "epochs_trained", "best_epoch",
        "best_val_loss", "best_val_acc", "test_loss", "test_acc", "time_s",
    ]
    row = {
        "label": result.get("label", ""),
        "run_name": config.run_name,
        "hidden_dim": config.hidden_dim,
        "n_layers": config.n_layers,
        "bias": config.bias,
        "n_features": config.n_features,
        "features": ",".join(config.features),
        "n_params": result["n_params"],
        "epochs_trained": result["epochs_trained"],
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"],
        "best_val_acc": result["best_val_acc"],
        "test_loss": result["test_loss"],
        "test_acc": result["test_acc"],
        "time_s": result.get("time_s", 0),
    }

    write_header = not RESULTS_FILE.exists()
    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# -----------------------------------------------------------------------
# Experiment 1: Model size scaling
# -----------------------------------------------------------------------

def exp_model_size(df):
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: MODEL SIZE SCALING")
    print("=" * 70)

    results = []
    for hidden_dim in [4, 8, 16, 32, 64]:
        for n_layers in [1, 2]:
            name = f"size_h{hidden_dim}_L{n_layers}"
            config = Config(
                hidden_dim=hidden_dim, n_layers=n_layers,
                epochs=50, patience=15, run_name=name, plot_every=50,
            )
            r = run_experiment(config, df=df, label=name)
            append_result(r, config)
            results.append(r | {"hidden_dim": hidden_dim, "n_layers": n_layers,
                                 "n_params": r["n_params"]})

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for nl in [1, 2]:
        subset = [r for r in results if r["n_layers"] == nl]
        params = [r["n_params"] for r in subset]
        val_acc = [r["best_val_acc"] for r in subset]
        test_acc = [r["test_acc"] for r in subset]
        val_loss = [r["best_val_loss"] for r in subset]

        axes[0].plot(params, val_loss, "o-", label=f"{nl}L")
        axes[1].plot(params, val_acc, "o-", label=f"{nl}L val")
        axes[1].plot(params, test_acc, "s--", alpha=0.6, label=f"{nl}L test")

    axes[0].set_xlabel("Parameters")
    axes[0].set_ylabel("Best Val Loss")
    axes[0].set_title("Loss vs Model Size")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Parameters")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs Model Size")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Param count table
    axes[2].axis("off")
    rows = [[r["hidden_dim"], r["n_layers"], r["n_params"],
             f"{r['best_val_acc']:.1%}", f"{r['test_acc']:.1%}"]
            for r in sorted(results, key=lambda x: x["n_params"])]
    table = axes[2].table(
        cellText=rows,
        colLabels=["h_dim", "layers", "params", "val_acc", "test_acc"],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    axes[2].set_title("Summary")

    fig.suptitle("Experiment 1: Model Size Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "exp1_model_size.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {RUNS_DIR / 'exp1_model_size.png'}")
    return results


# -----------------------------------------------------------------------
# Experiment 2: Feature ablation
# -----------------------------------------------------------------------

def exp_features(df):
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: FEATURE SCALING & ABLATION")
    print("=" * 70)

    all_features = ["ret_1", "ret_5", "volume_norm", "spread", "imbalance", "volatility"]

    results = []

    # Single features
    for feat in all_features:
        name = f"feat_single_{feat}"
        config = Config(
            hidden_dim=16, features=[feat],
            epochs=50, patience=15, run_name=name, plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": [feat], "n_feat": 1, "desc": feat})

    # Pairs: pick informative combos
    pairs = [
        ["ret_1", "volume_norm"],
        ["ret_1", "volatility"],
        ["ret_1", "spread"],
        ["ret_1", "imbalance"],
        ["volume_norm", "volatility"],
    ]
    for pair in pairs:
        name = f"feat_pair_{'_'.join(pair)}"
        config = Config(
            hidden_dim=16, features=pair,
            epochs=50, patience=15, run_name=name, plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": pair, "n_feat": 2, "desc": "+".join(pair)})

    # 3 features: top combinations
    triples = [
        ["ret_1", "volume_norm", "volatility"],
        ["ret_1", "spread", "imbalance"],
        ["ret_1", "volume_norm", "spread"],
    ]
    for triple in triples:
        name = f"feat_triple_{'_'.join(triple)}"
        config = Config(
            hidden_dim=16, features=triple,
            epochs=50, patience=15, run_name=name, plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": triple, "n_feat": 3, "desc": "+".join(triple)})

    # All 6
    name = "feat_all6"
    config = Config(
        hidden_dim=16, features=all_features,
        epochs=50, patience=15, run_name=name, plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": all_features, "n_feat": 6, "desc": "all_6"})

    # Leave-one-out from all 6
    for feat in all_features:
        subset = [f for f in all_features if f != feat]
        name = f"feat_drop_{feat}"
        config = Config(
            hidden_dim=16, features=subset,
            epochs=50, patience=15, run_name=name, plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": subset, "n_feat": 5, "desc": f"all-{feat}"})

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # Feature count scaling
    by_count = {}
    for r in results:
        n = r["n_feat"]
        if n not in by_count:
            by_count[n] = []
        by_count[n].append(r["best_val_acc"])

    counts = sorted(by_count.keys())
    means = [np.mean(by_count[c]) for c in counts]
    maxes = [np.max(by_count[c]) for c in counts]
    mins = [np.min(by_count[c]) for c in counts]

    axes[0].fill_between(counts, mins, maxes, alpha=0.2, color="tab:blue")
    axes[0].plot(counts, means, "o-", color="tab:blue", label="mean")
    axes[0].plot(counts, maxes, "v--", alpha=0.5, color="tab:green", label="max")
    axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_xlabel("Number of Features")
    axes[0].set_ylabel("Best Val Accuracy")
    axes[0].set_title("Accuracy vs Feature Count")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Single feature ranking
    singles = [r for r in results if r["n_feat"] == 1]
    singles.sort(key=lambda x: x["best_val_acc"], reverse=True)
    names = [r["desc"] for r in singles]
    accs = [r["best_val_acc"] for r in singles]
    colors = ["tab:green" if a > 0.5 else "tab:red" for a in accs]
    axes[1].barh(names, accs, color=colors)
    axes[1].axvline(0.5, color="gray", linestyle="--")
    axes[1].set_xlabel("Best Val Accuracy")
    axes[1].set_title("Single Feature Ranking")

    # Leave-one-out
    drops = [r for r in results if r["desc"].startswith("all-")]
    drops.sort(key=lambda x: x["best_val_acc"], reverse=True)
    names = [r["desc"] for r in drops]
    accs = [r["best_val_acc"] for r in drops]
    all6_acc = next(r["best_val_acc"] for r in results if r["desc"] == "all_6")
    axes[2].barh(names, accs, color="tab:blue")
    axes[2].axvline(all6_acc, color="red", linestyle="--", label=f"all 6: {all6_acc:.1%}")
    axes[2].set_xlabel("Best Val Accuracy")
    axes[2].set_title("Leave-One-Out (drop hurts if bar < red line)")
    axes[2].legend()

    fig.suptitle("Experiment 2: Feature Scaling & Ablation", fontsize=13)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "exp2_features.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {RUNS_DIR / 'exp2_features.png'}")
    return results


# -----------------------------------------------------------------------
# Experiment 3: Data size scaling
# -----------------------------------------------------------------------

def exp_data_size():
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: DATA SIZE SCALING")
    print("=" * 70)

    month_groups = [
        ["2024-12"],
        ["2024-11", "2024-12"],
        ["2024-09", "2024-10", "2024-11", "2024-12"],
        ["2024-06", "2024-07", "2024-08", "2024-09",
         "2024-10", "2024-11", "2024-12"],
    ]

    results = []
    for months in month_groups:
        df = download_klines(months=months)
        n_rows = len(df)
        name = f"data_{len(months)}mo_{n_rows}rows"
        config = Config(
            hidden_dim=16,
            epochs=50, patience=15, run_name=name, plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"n_months": len(months), "n_rows": n_rows})

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    n_rows = [r["n_rows"] for r in results]
    val_acc = [r["best_val_acc"] for r in results]
    val_loss = [r["best_val_loss"] for r in results]
    test_acc = [r["test_acc"] for r in results]

    axes[0].plot(n_rows, val_loss, "o-", color="tab:blue")
    axes[0].set_xlabel("Dataset Size (rows)")
    axes[0].set_ylabel("Best Val Loss")
    axes[0].set_title("Loss vs Data Size")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(n_rows, val_acc, "o-", label="val", color="tab:blue")
    axes[1].plot(n_rows, test_acc, "s--", label="test", color="tab:orange")
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Dataset Size (rows)")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs Data Size")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Experiment 3: Data Size Scaling", fontsize=13)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "exp3_data_size.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {RUNS_DIR / 'exp3_data_size.png'}")
    return results


# -----------------------------------------------------------------------
# Experiment 4: Bias ablation
# -----------------------------------------------------------------------

def exp_bias(df):
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: BIAS ABLATION")
    print("=" * 70)

    results = []
    for hidden_dim in [8, 16, 32]:
        for bias in [False, True]:
            name = f"bias_h{hidden_dim}_{'yes' if bias else 'no'}"
            config = Config(
                hidden_dim=hidden_dim, bias=bias,
                epochs=50, patience=15, run_name=name, plot_every=50,
            )
            r = run_experiment(config, df=df, label=name)
            append_result(r, config)
            results.append(r | {"hidden_dim": hidden_dim, "bias": bias})

    # Print comparison
    print("\nBias ablation summary:")
    for h in [8, 16, 32]:
        no = next(r for r in results if r["hidden_dim"] == h and not r["bias"])
        yes = next(r for r in results if r["hidden_dim"] == h and r["bias"])
        print(f"  h={h}: no_bias={no['best_val_acc']:.1%} ({no['n_params']}p) "
              f"vs bias={yes['best_val_acc']:.1%} ({yes['n_params']}p)")

    return results


# -----------------------------------------------------------------------
# Master summary
# -----------------------------------------------------------------------

def plot_summary():
    if not RESULTS_FILE.exists():
        print("No results file found")
        return

    df = pd.read_csv(RESULTS_FILE)
    print(f"\n{'=' * 70}")
    print("FULL RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"Total runs: {len(df)}")
    print(f"\nTop 10 by val accuracy:")
    top = df.nlargest(10, "best_val_acc")
    for _, row in top.iterrows():
        print(f"  {row['label']:<40} val={row['best_val_acc']:.1%}  "
              f"test={row['test_acc']:.1%}  params={row['n_params']}")

    print(f"\nBottom 5:")
    bottom = df.nsmallest(5, "best_val_acc")
    for _, row in bottom.iterrows():
        print(f"  {row['label']:<40} val={row['best_val_acc']:.1%}  "
              f"test={row['test_acc']:.1%}  params={row['n_params']}")


if __name__ == "__main__":
    # Clean previous results
    if RESULTS_FILE.exists():
        RESULTS_FILE.unlink()

    # Download full dataset once
    df_full = download_klines()
    print(f"Full dataset: {len(df_full)} rows")

    # Run all experiments
    exp_model_size(df_full)
    exp_features(df_full)
    exp_data_size()  # downloads subsets internally
    exp_bias(df_full)

    # Summary
    plot_summary()
