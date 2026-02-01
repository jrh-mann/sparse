#!/usr/bin/env python3
"""
Final Pareto frontier: compile and benchmark all optimized versions
using the correct unit selections from greedy ablation.
"""
import ctypes
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC

HIDDEN_DIM = 32
N_FEATURES = 40
N_CLASSES = 3
SEQ_LEN = 100
COMPILED_DIR = PROJECT_ROOT / "compiled"
CHECKPOINT = PROJECT_ROOT / "sparsify" / "runs" / "fi2010_h32_alllayers" / "model_sparse_final.pt"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"


def load_model():
    config = Config(hidden_dim=32, n_layers=1, bias=False,
                    features=[f"lob_{i}" for i in range(40)], seq_len=100)
    model = MicroRNN_MC(config, n_classes=3)
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def extract_weights(model):
    sd = model.state_dict()
    return (sd["rnn.weight_ih_l0"].numpy(),
            sd["rnn.weight_hh_l0"].numpy(),
            sd["output.weight"].numpy())


def get_nonzero(W):
    entries = []
    rows, cols = np.nonzero(W)
    for r, c in zip(rows, cols):
        entries.append((int(r), int(c), float(W[r, c])))
    return entries


def generate_c(nz_ih, nz_hh, nz_out, filename, hidden_dim=32):
    total = len(nz_ih) + len(nz_hh) + len(nz_out)
    lines = []
    lines.append(f"/* Auto-generated: {total} ops, H={hidden_dim} */")
    lines.append("#include <string.h>")
    lines.append(f"#define HIDDEN_DIM {hidden_dim}")
    lines.append(f"#define INPUT_DIM {N_FEATURES}")
    lines.append(f"#define OUTPUT_DIM {N_CLASSES}")
    lines.append(f"#define SEQ_LEN {SEQ_LEN}")
    lines.append("")
    lines.append("static void rnn_step(const float *x, const float *h_prev, float *h_new) {")
    lines.append("    float acc[HIDDEN_DIM];")
    lines.append("    memset(acc, 0, sizeof(acc));")
    for r, c, v in nz_ih:
        lines.append(f"    acc[{r}] += {v:.8e}f * x[{c}];")
    for r, c, v in nz_hh:
        lines.append(f"    acc[{r}] += {v:.8e}f * h_prev[{c}];")
    lines.append("    for (int i = 0; i < HIDDEN_DIM; i++) h_new[i] = acc[i] > 0.0f ? acc[i] : 0.0f;")
    lines.append("}")
    lines.append("")
    lines.append("static void output_layer(const float *h, float *logits) {")
    lines.append("    memset(logits, 0, OUTPUT_DIM * sizeof(float));")
    for r, c, v in nz_out:
        lines.append(f"    logits[{r}] += {v:.8e}f * h[{c}];")
    lines.append("}")
    lines.append("")
    lines.append("int sparse_rnn_predict(const float *input) {")
    lines.append("    float h[HIDDEN_DIM], h_new[HIDDEN_DIM];")
    lines.append("    memset(h, 0, sizeof(h));")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) { rnn_step(input + t * INPUT_DIM, h, h_new); memcpy(h, h_new, sizeof(h)); }")
    lines.append("    float logits[OUTPUT_DIM]; output_layer(h, logits);")
    lines.append("    int best = 0; for (int i = 1; i < OUTPUT_DIM; i++) { if (logits[i] > logits[best]) best = i; } return best;")
    lines.append("}")
    lines.append("")
    lines.append("void sparse_rnn_predict_batch(const float *input, int *out, int n_samples) {")
    lines.append("    for (int s = 0; s < n_samples; s++) out[s] = sparse_rnn_predict(input + s * SEQ_LEN * INPUT_DIM);")
    lines.append("}")
    lines.append("")
    lines.append("void sparse_rnn_logits(const float *input, float *logits_out) {")
    lines.append("    float h[HIDDEN_DIM], h_new[HIDDEN_DIM]; memset(h, 0, sizeof(h));")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) { rnn_step(input + t * INPUT_DIM, h, h_new); memcpy(h, h_new, sizeof(h)); }")
    lines.append("    output_layer(h, logits_out);")
    lines.append("}")

    c_path = COMPILED_DIR / filename
    with open(c_path, "w") as f:
        f.write("\n".join(lines))
    return c_path, total


def compile_lib(c_path, lib_name):
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    flags = ["-dynamiclib"] if platform.system() == "Darwin" else ["-shared", "-fPIC"]
    lib_path = COMPILED_DIR / f"{lib_name}{ext}"
    cmd = ["cc", "-O3", "-march=native", "-ffast-math"] + flags + ["-o", str(lib_path), str(c_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  FAILED: {r.stderr}")
        return None
    return lib_path


def load_c_lib(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    lib.sparse_rnn_predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.sparse_rnn_predict.restype = ctypes.c_int
    lib.sparse_rnn_predict_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.sparse_rnn_predict_batch.restype = None
    lib.sparse_rnn_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.sparse_rnn_logits.restype = None
    return lib


def c_predict_batch(lib, data):
    n = data.shape[0]
    flat = np.ascontiguousarray(data.reshape(-1), dtype=np.float32)
    ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out = np.zeros(n, dtype=np.int32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    lib.sparse_rnn_predict_batch(ptr, out_ptr, n)
    return out


def benchmark_c(lib, data, n_iters=30):
    n = data.shape[0]
    flat = np.ascontiguousarray(data.reshape(-1), dtype=np.float32)
    ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out = np.zeros(n, dtype=np.int32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    for _ in range(5):
        lib.sparse_rnn_predict_batch(ptr, out_ptr, n)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        lib.sparse_rnn_predict_batch(ptr, out_ptr, n)
    elapsed = (time.perf_counter() - t0) / n_iters
    return elapsed / n * 1e6


def reduced_graph(W_ih, W_hh, W_out, keep_units):
    """Keep only specified units, remap indices."""
    keep = sorted(keep_units)
    K = len(keep)
    old_to_new = {old: new for new, old in enumerate(keep)}

    new_ih = np.zeros((K, N_FEATURES), dtype=np.float32)
    new_hh = np.zeros((K, K), dtype=np.float32)
    new_out = np.zeros((N_CLASSES, K), dtype=np.float32)

    for new_idx, old_idx in enumerate(keep):
        new_ih[new_idx, :] = W_ih[old_idx, :]
        new_out[:, new_idx] = W_out[:, old_idx]
        for new_j, old_j in enumerate(keep):
            new_hh[new_idx, new_j] = W_hh[old_idx, old_j]

    return new_ih, new_hh, new_out, K


def dead_path_elimination(W_ih, W_hh, W_out, threshold):
    H = W_hh.shape[0]
    out_importance = np.max(np.abs(W_out), axis=0)
    importance = out_importance.copy()
    for _ in range(10):
        new_importance = out_importance.copy()
        for j in range(H):
            for i in range(H):
                if W_hh[i, j] != 0:
                    new_importance[j] = max(new_importance[j], abs(W_hh[i, j]) * importance[i])
        importance = new_importance

    new_ih = W_ih.copy()
    for h in range(H):
        for i in range(N_FEATURES):
            if W_ih[h, i] != 0 and abs(W_ih[h, i]) * importance[h] < threshold:
                new_ih[h, i] = 0

    new_hh = W_hh.copy()
    for i in range(H):
        for j in range(H):
            if W_hh[i, j] != 0 and abs(W_hh[i, j]) * importance[i] < threshold:
                new_hh[i, j] = 0

    new_out = W_out.copy()
    for o in range(N_CLASSES):
        for h in range(H):
            if W_out[o, h] != 0 and abs(W_out[o, h]) < threshold:
                new_out[o, h] = 0

    return new_ih, new_hh, new_out


def ema_substitution(W_ih, W_hh, W_out, ema_units=[24, 26, 6]):
    new_hh = W_hh.copy()
    for u in ema_units:
        for j in range(HIDDEN_DIM):
            if j != u and new_hh[u, j] != 0:
                new_hh[u, j] = 0.0
    return W_ih.copy(), new_hh, W_out.copy()


def main():
    print("=" * 70)
    print("FINAL PARETO FRONTIER EXPERIMENT")
    print("=" * 70)

    model = load_model()
    W_ih, W_hh, W_out = extract_weights(model)

    print("Loading test data...")
    _, _, test_loader, _ = prepare_fi2010(DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40)
    all_X, all_y = [], []
    for X, y in test_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    all_X = np.concatenate(all_X)
    all_y = np.concatenate(all_y)
    n_test = len(all_y)
    n_bench = min(5000, n_test)
    bench_X = np.ascontiguousarray(all_X[:n_bench], dtype=np.float32)
    print(f"Test: {n_test}, Bench: {n_bench}")

    results = []

    def evaluate_variant(name, level, c_path, lib_name, ops, hidden_dim=32, **extra):
        lp = compile_lib(c_path, lib_name)
        if lp is None:
            return
        lib = load_c_lib(lp)
        preds = c_predict_batch(lib, all_X)
        acc = np.mean(preds == all_y) * 100
        us = benchmark_c(lib, bench_X)
        print(f"  {name}: acc={acc:.2f}%, speed={us:.3f} us/sample, ops={ops}")
        entry = {"name": name, "level": level, "accuracy": round(acc, 2),
                 "us_per_sample": round(us, 3), "ops_per_timestep": ops}
        entry.update(extra)
        results.append(entry)
        return acc, us

    # --- Level 0: Baseline ---
    print("\n[L0] Baseline")
    evaluate_variant("L0: Baseline (246 ops)", 0,
                     COMPILED_DIR / "sparse_rnn.c", "pareto_l0", 246)

    # --- Level 1: Dead Path Elimination ---
    print("\n[L1] Dead Path Elimination")
    for thresh in [0.01, 0.05, 0.1]:
        new_ih, new_hh, new_out = dead_path_elimination(W_ih, W_hh, W_out, thresh)
        nz_ih, nz_hh, nz_out = get_nonzero(new_ih), get_nonzero(new_hh), get_nonzero(new_out)
        ops = len(nz_ih) + len(nz_hh) + len(nz_out)
        c_path, _ = generate_c(nz_ih, nz_hh, nz_out, f"pareto_l1_t{thresh}.c")
        evaluate_variant(f"L1: Dead paths (t={thresh}, {ops} ops)", 1,
                         c_path, f"pareto_l1_t{thresh}", ops, threshold=thresh)

    # --- Level 2: EMA Substitution ---
    print("\n[L2] EMA Substitution")
    new_ih, new_hh, new_out = ema_substitution(W_ih, W_hh, W_out)
    nz_ih, nz_hh, nz_out = get_nonzero(new_ih), get_nonzero(new_hh), get_nonzero(new_out)
    ops = len(nz_ih) + len(nz_hh) + len(nz_out)
    c_path, _ = generate_c(nz_ih, nz_hh, nz_out, "pareto_l2_ema.c")
    evaluate_variant(f"L2: EMA sub ({ops} ops)", 2, c_path, "pareto_l2_ema", ops)

    # Combined L2+L1
    new_ih2, new_hh2, new_out2 = dead_path_elimination(new_ih, new_hh, new_out, 0.05)
    nz_ih, nz_hh, nz_out = get_nonzero(new_ih2), get_nonzero(new_hh2), get_nonzero(new_out2)
    ops = len(nz_ih) + len(nz_hh) + len(nz_out)
    c_path, _ = generate_c(nz_ih, nz_hh, nz_out, "pareto_l2_combined.c")
    evaluate_variant(f"L2+L1: Combined ({ops} ops)", 2, c_path, "pareto_l2_combined", ops)

    # --- Level 3: Reduced Graph (greedy ablation) ---
    print("\n[L3] Reduced Graph (greedy ablation units)")
    # Best unit sets from ablation
    unit_sets = {
        24: [1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31],
        20: [1, 2, 3, 9, 10, 12, 13, 14, 17, 18, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31],
        16: [1, 3, 9, 10, 12, 13, 18, 20, 21, 22, 23, 24, 27, 28, 29, 31],
        12: [3, 9, 10, 12, 13, 20, 21, 22, 24, 28, 29, 31],
        10: [9, 10, 12, 13, 20, 21, 22, 24, 28, 31],
        8:  [9, 10, 12, 13, 20, 22, 24, 28],
    }

    for K, units in unit_sets.items():
        new_ih, new_hh, new_out, hdim = reduced_graph(W_ih, W_hh, W_out, units)
        nz_ih, nz_hh, nz_out = get_nonzero(new_ih), get_nonzero(new_hh), get_nonzero(new_out)
        ops = len(nz_ih) + len(nz_hh) + len(nz_out)
        c_path, _ = generate_c(nz_ih, nz_hh, nz_out, f"pareto_l3_k{K}.c", hidden_dim=K)
        evaluate_variant(f"L3: K={K} ({ops} ops)", 3, c_path, f"pareto_l3_k{K}", ops, K=K)

    # --- Level 4: Symbolic (already fitted) ---
    print("\n[L4] Symbolic")
    # Use the already-compiled version
    sym_path = COMPILED_DIR / "level4_symbolic.c"
    if sym_path.exists():
        evaluate_variant("L4: Symbolic (~15 ops)", 4, sym_path, "pareto_l4", 15)

    # --- PyTorch reference ---
    print("\n[Ref] PyTorch")
    bench_torch = torch.from_numpy(bench_X)
    for _ in range(3):
        with torch.no_grad():
            model(bench_torch)
    t0 = time.perf_counter()
    n_iters = 20
    for _ in range(n_iters):
        with torch.no_grad():
            model(bench_torch)
    us_pt = (time.perf_counter() - t0) / n_iters / n_bench * 1e6
    pt_preds = []
    with torch.no_grad():
        for X, y in test_loader:
            pt_preds.append(model(X).argmax(dim=1).numpy())
    pt_acc = np.mean(np.concatenate(pt_preds) == all_y) * 100
    print(f"  PyTorch: acc={pt_acc:.2f}%, speed={us_pt:.2f} us/sample")
    results.append({"name": "PyTorch (sparse weights)", "level": -1,
                     "accuracy": round(pt_acc, 2), "us_per_sample": round(us_pt, 2),
                     "ops_per_timestep": 246, "reference": True})
    results.append({"name": "Random baseline", "level": -2,
                     "accuracy": 33.3, "us_per_sample": 0.01,
                     "ops_per_timestep": 0, "reference": True})

    # --- Save ---
    with open(COMPILED_DIR / "pareto_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Name':50s} {'Acc%':>7s} {'us/samp':>9s} {'Ops':>6s}")
    print("-" * 75)
    for r in sorted(results, key=lambda x: -x["accuracy"]):
        print(f"{r['name']:50s} {r['accuracy']:7.2f} {r['us_per_sample']:9.3f} {r['ops_per_timestep']:6d}")

    # --- Plot ---
    print("\nGenerating Pareto frontier plot...")
    generate_plot(results)


def generate_plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(1, 1, figsize=(13, 8))

    colors = {-2: "gray", -1: "black", 0: "#1f77b4", 1: "#ff7f0e",
              2: "#2ca02c", 3: "#d62728", 4: "#9467bd"}
    markers = {-2: "x", -1: "s", 0: "o", 1: "^", 2: "D", 3: "v", 4: "*"}

    for r in results:
        level = r["level"]
        ax.scatter(r["us_per_sample"], r["accuracy"],
                   c=colors.get(level, "gray"), marker=markers.get(level, "o"),
                   s=150 if level >= 0 else 100, zorder=5,
                   edgecolors="black", linewidth=0.5)
        ax.annotate(r["name"], (r["us_per_sample"], r["accuracy"]),
                    xytext=(8, 6), textcoords="offset points", fontsize=7, alpha=0.85)

    # Pareto frontier
    points = [(r["us_per_sample"], r["accuracy"]) for r in results]
    points.sort(key=lambda x: x[0])
    pareto = []
    max_acc = -1
    for speed, acc in points:
        if acc > max_acc:
            pareto.append((speed, acc))
            max_acc = acc
    if len(pareto) > 1:
        ax.plot([p[0] for p in pareto], [p[1] for p in pareto],
                "k--", alpha=0.4, linewidth=1.5)

    ax.set_xlabel("Latency (us/sample)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Sparse RNN: Accuracy vs Speed Pareto Frontier\n(Algorithm-level optimizations via interpretability)", fontsize=13)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(30, max(r["accuracy"] for r in results) + 3)

    legend_elements = [
        Line2D([0], [0], marker="x", color="gray", ls="None", ms=8, label="Random baseline"),
        Line2D([0], [0], marker="s", color="black", ls="None", ms=8, label="PyTorch reference"),
        Line2D([0], [0], marker="o", color="#1f77b4", ls="None", ms=8, label="L0: Baseline"),
        Line2D([0], [0], marker="^", color="#ff7f0e", ls="None", ms=8, label="L1: Dead path elim"),
        Line2D([0], [0], marker="D", color="#2ca02c", ls="None", ms=8, label="L2: EMA substitution"),
        Line2D([0], [0], marker="v", color="#d62728", ls="None", ms=8, label="L3: Reduced graph"),
        Line2D([0], [0], marker="*", color="#9467bd", ls="None", ms=10, label="L4: Symbolic"),
        Line2D([0], [0], ls="--", color="black", alpha=0.4, label="Pareto frontier"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    out = COMPILED_DIR / "pareto_frontier.png"
    fig.savefig(out, dpi=150)
    print(f"  Saved: {out}")
    plt.close()


if __name__ == "__main__":
    main()
