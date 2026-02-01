import json
from dataclasses import replace
from pathlib import Path
from typing import List

from config import Config
from train import train as train_run
from plot import plot_sweep_comparison


def sweep(base_config: Config, sweep_params: dict,
          data_loaders=None) -> List[dict]:
    """
    Run a sweep over hyperparameter combinations.

    sweep_params: dict mapping param names to lists of values.
        e.g. {"hidden_dim": [4, 8, 12, 24], "n_layers": [1, 2]}

    Returns list of result dicts (one per run).
    """
    # Build all combos
    combos = [{}]
    for key, values in sweep_params.items():
        new_combos = []
        for combo in combos:
            for v in values:
                new_combos.append({**combo, key: v})
        combos = new_combos

    results = []
    run_dirs = []

    for i, combo in enumerate(combos):
        # Build run name from params
        name_parts = [f"{k}={v}" for k, v in combo.items()]
        run_name = "_".join(name_parts)

        config = replace(base_config, run_name=run_name, **combo)

        print(f"\n{'='*60}")
        print(f"Sweep {i+1}/{len(combos)}: {run_name}")
        print(f"{'='*60}")

        result = train_run(config)
        result["sweep_params"] = combo
        results.append(result)
        run_dirs.append(result["run_dir"])

    # Comparison plot
    if len(run_dirs) > 1:
        out_path = Path(base_config.runs_dir) / "sweep_comparison.png"
        plot_sweep_comparison(run_dirs, out_path)
        print(f"\nSweep comparison saved to {out_path}")

    # Summary table
    print(f"\n{'='*60}")
    print("SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'Run':<30} {'Params':>7} {'Best Val Acc':>12} {'Test Acc':>10} {'Epoch':>6}")
    print("-" * 70)
    for r in sorted(results, key=lambda x: x["best_val_acc"], reverse=True):
        run = Path(r["run_dir"]).name
        test_str = f"{r['test_acc']:.1%}" if r["test_acc"] is not None else "N/A"
        print(f"{run:<30} {r['n_params']:>7} {r['best_val_acc']:>11.1%} "
              f"{test_str:>10} {r['best_epoch']:>6}")

    return results


if __name__ == "__main__":
    base = Config(epochs=50, patience=10)
    sweep(base, {
        "hidden_dim": [4, 8, 12, 24, 48],
        "n_layers": [1, 2],
    })
