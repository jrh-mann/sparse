#!/usr/bin/env python3
"""
Comprehensive benchmark and verification for all sparse RNN versions.
Compiles, verifies predictions match PyTorch, and benchmarks all versions.

Usage:
    python3 compiled/benchmark_all.py
"""
import ctypes
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC, evaluate

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HIDDEN_DIM = 32
N_FEATURES = 40
N_CLASSES = 3
SEQ_LEN = 100
HORIZON = 100
BATCH_SIZE = 256
CHECKPOINT = PROJECT_ROOT / "sparsify" / "runs" / "fi2010_h32_alllayers" / "model_sparse_final.pt"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"
COMPILED_DIR = PROJECT_ROOT / "compiled"


def build_model():
    config = Config(
        hidden_dim=HIDDEN_DIM, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(N_FEATURES)],
        seq_len=SEQ_LEN,
    )
    return MicroRNN_MC(config, n_classes=N_CLASSES)


def load_pytorch_model():
    model = build_model()
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def compile_lib(c_source, lib_name, extra_flags=None):
    """Compile a C source file into a shared library."""
    if extra_flags is None:
        extra_flags = []

    if platform.system() == "Darwin":
        ext = ".dylib"
        base_flags = ["-dynamiclib"]
    else:
        ext = ".so"
        base_flags = ["-shared", "-fPIC"]

    lib_path = COMPILED_DIR / f"{lib_name}{ext}"
    src_path = COMPILED_DIR / c_source

    cmd = ["cc", "-O3", "-march=native", "-ffast-math"] + base_flags + extra_flags + ["-o", str(lib_path), str(src_path)]
    print(f"  Compiling: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Compilation FAILED:\n{result.stderr}")
        return None
    print(f"  OK: {lib_path}")
    return lib_path


def load_c_library(lib_path):
    """Load the shared library and set up ctypes function signatures."""
    lib = ctypes.CDLL(str(lib_path))

    # int sparse_rnn_predict(const float *input)
    lib.sparse_rnn_predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.sparse_rnn_predict.restype = ctypes.c_int

    # void sparse_rnn_predict_batch(const float *input, int *out, int n_samples)
    lib.sparse_rnn_predict_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    lib.sparse_rnn_predict_batch.restype = None

    # void sparse_rnn_logits(const float *input, float *logits_out)
    lib.sparse_rnn_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sparse_rnn_logits.restype = None

    return lib


def c_predict_batch(lib, inputs_np):
    """Run C batch prediction. inputs_np: (N, SEQ_LEN, INPUT_DIM) float32."""
    n = inputs_np.shape[0]
    flat = np.ascontiguousarray(inputs_np.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out = np.zeros(n, dtype=np.int32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    lib.sparse_rnn_predict_batch(input_ptr, out_ptr, n)
    return out


def c_get_logits(lib, input_np):
    """Get logits for a single sample."""
    flat = np.ascontiguousarray(input_np.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    logits = np.zeros(N_CLASSES, dtype=np.float32)
    logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.sparse_rnn_logits(input_ptr, logits_ptr)
    return logits


def benchmark_lib(lib, data, n_iters=20, label=""):
    """Benchmark a C library on batch data."""
    n = data.shape[0]
    flat = np.ascontiguousarray(data.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out = np.zeros(n, dtype=np.int32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    # Warmup
    for _ in range(3):
        lib.sparse_rnn_predict_batch(input_ptr, out_ptr, n)

    # Timed runs
    t0 = time.perf_counter()
    for _ in range(n_iters):
        lib.sparse_rnn_predict_batch(input_ptr, out_ptr, n)
    elapsed = (time.perf_counter() - t0) / n_iters
    us_per_sample = elapsed / n * 1e6

    print(f"  {label:25s}: {elapsed*1000:.3f} ms total, {us_per_sample:.2f} us/sample")
    return us_per_sample, out


def main():
    print("=" * 70)
    print("SPARSE RNN: Comprehensive Benchmark & Verification")
    print("=" * 70)

    # ---- Step 1: Compile all versions ----
    print("\n[1] Compiling all C versions...")

    # Original with O3
    lib_path_orig = compile_lib("sparse_rnn.c", "sparse_rnn_o3")
    # Optimized float (register-only, macro-unrolled)
    lib_path_fast = compile_lib("sparse_rnn_fast.c", "sparse_rnn_fast")
    # NEON batch-of-4 (processes 4 samples simultaneously)
    lib_path_batch4 = compile_lib("sparse_rnn_int8.c", "sparse_rnn_int8")

    libs = {}
    if lib_path_orig:
        libs["Original (O3)"] = load_c_library(lib_path_orig)
    if lib_path_fast:
        libs["Optimized scalar"] = load_c_library(lib_path_fast)
    if lib_path_batch4:
        libs["NEON batch-of-4"] = load_c_library(lib_path_batch4)

    if not libs:
        print("No libraries compiled successfully!")
        sys.exit(1)

    # ---- Step 2: Load PyTorch model ----
    print("\n[2] Loading PyTorch model...")
    model = load_pytorch_model()
    total_nz = sum((p.data != 0).sum().item() for p in model.parameters())
    print(f"  Non-zero weights: {total_nz}")

    # ---- Step 3: Load test data ----
    print("\n[3] Loading FI-2010 test data...")
    _, _, test_loader, info = prepare_fi2010(
        DATA_DIR, horizon=HORIZON, T=SEQ_LEN, batch_size=BATCH_SIZE, n_features=N_FEATURES,
    )
    all_X = []
    all_y = []
    for X, y in test_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    all_X = np.concatenate(all_X, axis=0)
    all_y = np.concatenate(all_y, axis=0)
    n_test = len(all_y)
    print(f"  Test samples: {n_test}")

    # ---- Step 4: Get PyTorch predictions ----
    print("\n[4] Running PyTorch predictions...")
    pytorch_preds = []
    model.eval()
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X)
            preds = logits.argmax(dim=1).numpy()
            pytorch_preds.append(preds)
    pytorch_preds = np.concatenate(pytorch_preds)

    # ---- Step 5: Verify each version ----
    print("\n[5] Verifying predictions for each version...")
    for name, lib in libs.items():
        c_preds = c_predict_batch(lib, all_X)
        match = (pytorch_preds == c_preds).sum()
        mismatch = n_test - match
        match_pct = match / n_test * 100

        c_acc = (c_preds == all_y).mean() * 100
        pytorch_acc = (pytorch_preds == all_y).mean() * 100

        status = "PASS" if mismatch == 0 else ("OK (within tolerance)" if match_pct >= 99.5 else "FAIL")
        print(f"  {name:25s}: {match}/{n_test} match ({match_pct:.4f}%)  acc={c_acc:.2f}%  [{status}]")

        if mismatch > 0 and mismatch <= 20:
            mismatch_idx = np.where(pytorch_preds != c_preds)[0]
            print(f"    Mismatched indices: {mismatch_idx[:10]}")

    # ---- Step 6: Verify logits for optimized float (first 10 samples) ----
    if "Optimized scalar" in libs:
        print("\n[6] Verifying logits match for optimized scalar (first 10)...")
        fast_lib = libs["Optimized scalar"]
        max_diff = 0.0
        for i in range(min(10, n_test)):
            x_torch = torch.from_numpy(all_X[i:i+1])
            with torch.no_grad():
                lt = model(x_torch).numpy()[0]
            lc = c_get_logits(fast_lib, all_X[i])
            diff = np.abs(lt - lc).max()
            max_diff = max(max_diff, diff)
            match_str = "OK" if lt.argmax() == lc.argmax() else "MISMATCH"
            print(f"    Sample {i}: maxdiff={diff:.2e}  {match_str}")
        print(f"    Max logit diff: {max_diff:.2e}")

    # ---- Step 7: Benchmark all versions ----
    print("\n[7] Benchmarking all versions...")
    n_bench = min(5000, n_test)
    n_iters = 30
    bench_X = np.ascontiguousarray(all_X[:n_bench], dtype=np.float32)
    bench_X_torch = torch.from_numpy(bench_X)

    # PyTorch benchmark
    for _ in range(3):
        with torch.no_grad():
            _ = model(bench_X_torch)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.no_grad():
            _ = model(bench_X_torch)
    t_pytorch = (time.perf_counter() - t0) / n_iters
    pytorch_us = t_pytorch / n_bench * 1e6
    print(f"  {'PyTorch':25s}: {t_pytorch*1000:.3f} ms total, {pytorch_us:.2f} us/sample")

    # C versions benchmark
    results = {}
    for name, lib in libs.items():
        us, _ = benchmark_lib(lib, bench_X, n_iters=n_iters, label=name)
        results[name] = us

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Test samples:         {n_test}")
    print(f"  Benchmark samples:    {n_bench}")
    print(f"  Benchmark iterations: {n_iters}")
    print()
    print(f"  {'Version':25s} {'us/sample':>12s} {'Speedup vs PyTorch':>20s} {'Speedup vs Original':>22s}")
    print(f"  {'-'*25} {'-'*12} {'-'*20} {'-'*22}")

    orig_us = results.get("Original (O3)", pytorch_us)

    print(f"  {'PyTorch':25s} {pytorch_us:12.2f} {'1.0x':>20s} {pytorch_us/orig_us:>20.1f}x")
    for name, us in results.items():
        speedup_pt = pytorch_us / us
        speedup_orig = orig_us / us
        print(f"  {name:25s} {us:12.2f} {speedup_pt:>19.1f}x {speedup_orig:>21.1f}x")

    print("=" * 70)


if __name__ == "__main__":
    main()
