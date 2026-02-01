"""
Compile and benchmark all pruned checkpoints.

For each pruned checkpoint at writeup/pruned_checkpoints/<model>_s<XX>.pt:
  1. Load the model
  2. Compile to C via sparse_compiler
  3. Build shared library
  4. Run benchmark (PyTorch vs C speed comparison)

Outputs:
  writeup/pruning_results/benchmark_results.json
  writeup/pruning_results/speedup_graph.png

Watch progress:
    tail -f writeup/benchmark_all.log
"""
import sys
import json
import time
import re
from pathlib import Path
from datetime import datetime

import torch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC
from train_fi2010_transformer import MicroTransformer
from sparse_compiler.trace import trace_model
from sparse_compiler.compile import compile_to_c
from sparse_compiler.verify import compile_shared_library, verify_compiled

DATA_DIR = ROOT / "data" / "fi2010"
PRUNED_DIR = ROOT / "writeup" / "pruned_checkpoints"
RESULTS_DIR = ROOT / "writeup" / "pruning_results"
COMPILED_DIR = ROOT / "writeup" / "compiled_benchmarks"
COMPILED_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = ROOT / "writeup" / "benchmark_all.log"

# Model configs: tag -> build params
MODEL_CONFIGS = {
    "rnn_h8": {"arch": "rnn", "hidden_dim": 8},
    "rnn_h16": {"arch": "rnn", "hidden_dim": 16},
    "rnn_h32": {"arch": "rnn", "hidden_dim": 32},
    "trans_d8": {"arch": "transformer", "d_model": 8, "dim_feedforward": 32},
    "trans_d16": {"arch": "transformer", "d_model": 16, "dim_feedforward": 64},
    "trans_d32": {"arch": "transformer", "d_model": 32, "dim_feedforward": 128},
}


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def build_model(tag, state_dict):
    cfg = MODEL_CONFIGS[tag]
    if cfg["arch"] == "rnn":
        config = Config(
            hidden_dim=cfg["hidden_dim"], n_layers=1, bias=False,
            features=[f"lob_{i}" for i in range(40)], seq_len=100,
        )
        model = MicroRNN_MC(config, n_classes=3)
    else:
        model = MicroTransformer(
            n_features=40, d_model=cfg["d_model"], nhead=1,
            dim_feedforward=cfg["dim_feedforward"],
            seq_len=100, n_classes=3, bias=False,
        )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_sparsity(state_dict, prunable_prefix=""):
    total = 0
    zeros = 0
    for name, w in state_dict.items():
        if "weight" in name:
            total += w.numel()
            zeros += (w == 0).sum().item()
    return zeros / max(total, 1)


def compile_and_benchmark(tag, ckpt_path, test_inputs, test_labels):
    """Compile one checkpoint and benchmark it."""
    cfg = MODEL_CONFIGS[tag]
    arch = cfg["arch"]

    state_dict = torch.load(ckpt_path, weights_only=True)
    model = build_model(tag, state_dict)
    sparsity = get_sparsity(state_dict)

    # Compile to C
    c_path = COMPILED_DIR / f"{ckpt_path.stem}.c"
    traced = trace_model(model, arch, seq_len=100)
    compile_to_c(traced, state_dict, output_path=str(c_path))

    # Build shared library
    lib_path = compile_shared_library(str(c_path))

    # Benchmark
    results = verify_compiled(
        model=model,
        lib_path=str(lib_path),
        test_inputs=test_inputs,
        test_labels=test_labels,
        arch=arch,
        n_classes=3,
    )

    return {
        "model": tag,
        "checkpoint": ckpt_path.name,
        "sparsity": round(sparsity, 4),
        "arch": arch,
        "c_accuracy": results.get("c_accuracy", None),
        "pytorch_accuracy": results.get("pytorch_accuracy", None),
        "match_rate": results.get("match_rate", None),
        "pytorch_us_per_sample": results.get("pytorch_us_per_sample", None),
        "c_us_per_sample": results.get("c_us_per_sample", None),
        "speedup": results.get("speedup", None),
        "c_file": str(c_path),
        "lib_file": str(lib_path),
    }


def plot_speedup(all_results):
    """Generate speedup vs sparsity graph."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Compiled Sparse Model Performance", fontsize=14, fontweight="bold")

    colors = {
        "rnn_h8": "#e74c3c", "rnn_h16": "#c0392b", "rnn_h32": "#922b21",
        "trans_d8": "#3498db", "trans_d16": "#2980b9", "trans_d32": "#1f618d",
    }
    markers = {
        "rnn_h8": "o", "rnn_h16": "s", "rnn_h32": "D",
        "trans_d8": "^", "trans_d16": "v", "trans_d32": "p",
    }

    # Group by model
    by_model = {}
    for r in all_results:
        tag = r["model"]
        if tag not in by_model:
            by_model[tag] = []
        by_model[tag].append(r)

    for tag in ["rnn_h8", "rnn_h16", "rnn_h32", "trans_d8", "trans_d16", "trans_d32"]:
        if tag not in by_model:
            continue
        data = sorted(by_model[tag], key=lambda r: r["sparsity"])
        sps = [r["sparsity"] * 100 for r in data]
        speedups = [r["speedup"] for r in data if r["speedup"] is not None]
        c_us = [r["c_us_per_sample"] for r in data if r["c_us_per_sample"] is not None]

        if speedups:
            ax1.plot(sps[:len(speedups)], speedups, f"{markers.get(tag, 'o')}-",
                    label=tag, color=colors.get(tag, "gray"), linewidth=2, markersize=6)
        if c_us:
            ax2.plot(sps[:len(c_us)], c_us, f"{markers.get(tag, 'o')}-",
                    label=tag, color=colors.get(tag, "gray"), linewidth=2, markersize=6)

    ax1.set_xlabel("Sparsity (%)")
    ax1.set_ylabel("Speedup (C vs PyTorch)")
    ax1.set_title("Compilation Speedup")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(1, color="black", linestyle=":", alpha=0.3)

    ax2.set_xlabel("Sparsity (%)")
    ax2.set_ylabel("Latency (us/sample)")
    ax2.set_title("C Inference Latency")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = RESULTS_DIR / "speedup_graph.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {out_path}")


def main():
    with open(LOG_FILE, "w") as f:
        f.write(f"=== Benchmark all — {datetime.now().isoformat()} ===\n\n")

    log("Loading FI-2010 test data...")
    _, _, test_ld, _ = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )
    all_X, all_y = [], []
    for X, y in test_ld:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    test_inputs = np.concatenate(all_X)
    test_labels = np.concatenate(all_y)
    log(f"Test data: {test_inputs.shape}")

    # Find all pruned checkpoints
    checkpoints = sorted(PRUNED_DIR.glob("*.pt"))
    log(f"Found {len(checkpoints)} checkpoints")

    all_results = []

    for ckpt_path in checkpoints:
        # Parse tag from filename: e.g. "rnn_h8_s05.pt" -> tag="rnn_h8"
        name = ckpt_path.stem  # "rnn_h8_s05"
        # Find the tag by matching against known configs
        tag = None
        for t in MODEL_CONFIGS:
            if name.startswith(t + "_s"):
                tag = t
                break
        if tag is None:
            log(f"  Skipping unknown checkpoint: {ckpt_path.name}")
            continue

        log(f"  Compiling & benchmarking: {ckpt_path.name}")
        try:
            result = compile_and_benchmark(tag, ckpt_path, test_inputs, test_labels)
            all_results.append(result)
            log(f"    sparsity={result['sparsity']:.0%} speedup={result['speedup']:.1f}x "
                f"c_acc={result['c_accuracy']:.2%} latency={result['c_us_per_sample']:.1f}us/sample")
        except Exception as e:
            log(f"    ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    out_path = RESULTS_DIR / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"Saved {out_path}")

    # Generate graph
    if all_results:
        plot_speedup(all_results)

    # Summary
    log(f"\n{'='*70}")
    log("BENCHMARK SUMMARY")
    log(f"{'='*70}")
    log(f"{'Checkpoint':>25s} {'Sparsity':>9s} {'Speedup':>8s} {'C us/samp':>10s} {'C Acc':>7s}")
    log("-" * 65)
    for r in all_results:
        speedup = f"{r['speedup']:.1f}x" if r['speedup'] else "N/A"
        c_us = f"{r['c_us_per_sample']:.1f}" if r['c_us_per_sample'] else "N/A"
        c_acc = f"{r['c_accuracy']:.2%}" if r['c_accuracy'] else "N/A"
        log(f"{r['checkpoint']:>25s} {r['sparsity']:>8.0%} {speedup:>8s} {c_us:>10s} {c_acc:>7s}")
    log(f"{'='*70}")


if __name__ == "__main__":
    main()
