"""
Volatility forecasting experiments: model size, features, data size.
"""
import csv
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config
from data import download_klines, prepare_data, FEATURES
from train import train


RUNS_DIR = Path("runs_vol")
RESULTS_FILE = RUNS_DIR / "all_results.csv"

VOL_FEATURES = ["rv_5", "rv_10", "rv_30", "rv_60", "spread", "volume_norm", "abs_ret_1", "ret_1"]


def run_experiment(config, df=None, label=None):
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
    print("EXPERIMENT 1: MODEL SIZE SCALING (volatility)")
    print("=" * 70)

    results = []
    for hidden_dim in [4, 8, 16, 32, 64]:
        for n_layers in [1, 2]:
            name = f"vol_size_h{hidden_dim}_L{n_layers}"
            config = Config(
                hidden_dim=hidden_dim, n_layers=n_layers,
                features=VOL_FEATURES, task="volatility",
                epochs=50, patience=15,
                run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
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
    axes[0].set_xlabel("Parameters"); axes[0].set_ylabel("Best Val Loss")
    axes[0].set_title("Loss vs Model Size"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Parameters"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs Model Size"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].axis("off")
    rows = [[r["hidden_dim"], r["n_layers"], r["n_params"],
             f"{r['best_val_acc']:.1%}", f"{r['test_acc']:.1%}"]
            for r in sorted(results, key=lambda x: x["n_params"])]
    table = axes[2].table(cellText=rows,
        colLabels=["h_dim", "layers", "params", "val_acc", "test_acc"], loc="center")
    table.auto_set_font_size(False); table.set_fontsize(9)
    axes[2].set_title("Summary")
    fig.suptitle("Exp 1: Model Size Scaling (Volatility)", fontsize=13)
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
    print("EXPERIMENT 2: FEATURE SCALING & ABLATION (volatility)")
    print("=" * 70)

    results = []

    # Single features
    for feat in VOL_FEATURES:
        name = f"vol_feat_single_{feat}"
        config = Config(
            hidden_dim=16, features=[feat], task="volatility",
            epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": [feat], "n_feat": 1, "desc": feat})

    # HAR-only (rv_5, rv_10, rv_30, rv_60)
    har_feats = ["rv_5", "rv_10", "rv_30", "rv_60"]
    name = "vol_feat_har_only"
    config = Config(
        hidden_dim=16, features=har_feats, task="volatility",
        epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": har_feats, "n_feat": 4, "desc": "HAR(4)"})

    # Micro-only (spread, volume_norm, abs_ret_1, ret_1)
    micro_feats = ["spread", "volume_norm", "abs_ret_1", "ret_1"]
    name = "vol_feat_micro_only"
    config = Config(
        hidden_dim=16, features=micro_feats, task="volatility",
        epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": micro_feats, "n_feat": 4, "desc": "Micro(4)"})

    # All 8
    name = "vol_feat_all8"
    config = Config(
        hidden_dim=16, features=VOL_FEATURES, task="volatility",
        epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": VOL_FEATURES, "n_feat": 8, "desc": "All(8)"})

    # HAR + spread (minimal informative set)
    name = "vol_feat_har_spread"
    config = Config(
        hidden_dim=16, features=["rv_5", "rv_10", "rv_30", "rv_60", "spread"],
        task="volatility", epochs=50, patience=15,
        run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": ["rv_5", "rv_10", "rv_30", "rv_60", "spread"],
                         "n_feat": 5, "desc": "HAR+spread"})

    # rv_30 + spread (minimal pair)
    name = "vol_feat_rv30_spread"
    config = Config(
        hidden_dim=16, features=["rv_30", "spread"], task="volatility",
        epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
    )
    r = run_experiment(config, df=df, label=name)
    append_result(r, config)
    results.append(r | {"features": ["rv_30", "spread"], "n_feat": 2, "desc": "rv30+spread"})

    # Leave-one-out from all 8
    for feat in VOL_FEATURES:
        subset = [f for f in VOL_FEATURES if f != feat]
        name = f"vol_feat_drop_{feat}"
        config = Config(
            hidden_dim=16, features=subset, task="volatility",
            epochs=50, patience=15, run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
        )
        r = run_experiment(config, df=df, label=name)
        append_result(r, config)
        results.append(r | {"features": subset, "n_feat": 7, "desc": f"all-{feat}"})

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
    axes[0].set_xlabel("Number of Features"); axes[0].set_ylabel("Best Val Accuracy")
    axes[0].set_title("Accuracy vs Feature Count"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Single feature ranking
    singles = [r for r in results if r["n_feat"] == 1]
    singles.sort(key=lambda x: x["best_val_acc"], reverse=True)
    names = [r["desc"] for r in singles]
    accs = [r["best_val_acc"] for r in singles]
    colors = ["tab:green" if a > 0.55 else "tab:orange" if a > 0.5 else "tab:red" for a in accs]
    axes[1].barh(names, accs, color=colors)
    axes[1].axvline(0.5, color="gray", linestyle="--")
    axes[1].set_xlabel("Best Val Accuracy"); axes[1].set_title("Single Feature Ranking")

    # Leave-one-out
    drops = [r for r in results if r["desc"].startswith("all-")]
    drops.sort(key=lambda x: x["best_val_acc"], reverse=True)
    dnames = [r["desc"] for r in drops]
    daccs = [r["best_val_acc"] for r in drops]
    all8_acc = next(r["best_val_acc"] for r in results if r["desc"] == "All(8)")
    axes[2].barh(dnames, daccs, color="tab:blue")
    axes[2].axvline(all8_acc, color="red", linestyle="--", label=f"all 8: {all8_acc:.1%}")
    axes[2].set_xlabel("Best Val Accuracy")
    axes[2].set_title("Leave-One-Out"); axes[2].legend()

    fig.suptitle("Exp 2: Feature Scaling & Ablation (Volatility)", fontsize=13)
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
    print("EXPERIMENT 3: DATA SIZE SCALING (volatility)")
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
        name = f"vol_data_{len(months)}mo_{n_rows}rows"
        config = Config(
            hidden_dim=16, features=VOL_FEATURES, task="volatility",
            epochs=50, patience=15,
            run_name=name, runs_dir=str(RUNS_DIR), plot_every=50,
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
    axes[0].set_xlabel("Dataset Size (rows)"); axes[0].set_ylabel("Best Val Loss")
    axes[0].set_title("Loss vs Data Size"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(n_rows, val_acc, "o-", label="val", color="tab:blue")
    axes[1].plot(n_rows, test_acc, "s--", label="test", color="tab:orange")
    axes[1].axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Dataset Size (rows)"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs Data Size"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.suptitle("Exp 3: Data Size Scaling (Volatility)", fontsize=13)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / "exp3_data_size.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved: {RUNS_DIR / 'exp3_data_size.png'}")
    return results


# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------

def plot_summary():
    if not RESULTS_FILE.exists():
        return
    df = pd.read_csv(RESULTS_FILE)
    print(f"\n{'=' * 70}")
    print("FULL RESULTS SUMMARY (VOLATILITY)")
    print(f"{'=' * 70}")
    print(f"Total runs: {len(df)}")
    print(f"\nTop 10 by val accuracy:")
    top = df.nlargest(10, "best_val_acc")
    for _, row in top.iterrows():
        print(f"  {row['label']:<45} val={row['best_val_acc']:.1%}  "
              f"test={row['test_acc']:.1%}  params={row['n_params']}")
    print(f"\nBottom 5:")
    bottom = df.nsmallest(5, "best_val_acc")
    for _, row in bottom.iterrows():
        print(f"  {row['label']:<45} val={row['best_val_acc']:.1%}  "
              f"test={row['test_acc']:.1%}  params={row['n_params']}")


if __name__ == "__main__":
    if RESULTS_FILE.exists():
        RESULTS_FILE.unlink()

    df_full = download_klines()
    print(f"Full dataset: {len(df_full)} rows")

    exp_model_size(df_full)
    exp_features(df_full)
    exp_data_size()
    plot_summary()
