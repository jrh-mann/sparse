#!/usr/bin/env python3
"""
Verify that the compiled C sparse RNN matches the PyTorch model exactly.
Also benchmarks inference speed of both.

Usage:
    python3 compiled/verify_compiled.py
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
C_SOURCE = PROJECT_ROOT / "compiled" / "sparse_rnn.c"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"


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


def compile_shared_library():
    """Compile sparse_rnn.c into a shared library and return the path."""
    if platform.system() == "Darwin":
        ext = ".dylib"
        extra_flags = ["-dynamiclib"]
    else:
        ext = ".so"
        extra_flags = ["-shared", "-fPIC"]

    lib_path = C_SOURCE.parent / f"sparse_rnn{ext}"

    cmd = ["cc", "-O2"] + extra_flags + ["-o", str(lib_path), str(C_SOURCE)]
    print(f"Compiling: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Compilation FAILED:\n{result.stderr}")
        sys.exit(1)
    print(f"Compiled shared library: {lib_path}")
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
    """Get logits for a single sample. input_np: (SEQ_LEN, INPUT_DIM) float32."""
    flat = np.ascontiguousarray(input_np.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    logits = np.zeros(N_CLASSES, dtype=np.float32)
    logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.sparse_rnn_logits(input_ptr, logits_ptr)
    return logits


def main():
    print("=" * 70)
    print("SPARSE RNN: PyTorch vs Compiled C Verification")
    print("=" * 70)

    # ---- Step 1: Compile ----
    print("\n[1] Compiling C code...")
    lib_path = compile_shared_library()
    lib = load_c_library(lib_path)

    # ---- Step 2: Load PyTorch model ----
    print("\n[2] Loading PyTorch model...")
    model = load_pytorch_model()

    # Count non-zero weights
    total_nz = sum((p.data != 0).sum().item() for p in model.parameters())
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_p} total, {total_nz} non-zero ({total_nz/total_p:.1%} dense)")

    # ---- Step 3: Load test data ----
    print("\n[3] Loading FI-2010 test data...")
    _, _, test_loader, info = prepare_fi2010(
        DATA_DIR, horizon=HORIZON, T=SEQ_LEN, batch_size=BATCH_SIZE, n_features=N_FEATURES,
    )

    # Collect all test data
    all_X = []
    all_y = []
    for X, y in test_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    all_X = np.concatenate(all_X, axis=0)  # (N, 100, 40)
    all_y = np.concatenate(all_y, axis=0)  # (N,)
    n_test = len(all_y)
    print(f"  Test samples: {n_test}")

    # ---- Step 4: Verify logits on a few samples ----
    print("\n[4] Verifying logits match (first 10 samples)...")
    model.eval()
    max_logit_diff = 0.0
    for i in range(min(10, n_test)):
        x_torch = torch.from_numpy(all_X[i:i+1])  # (1, 100, 40)
        with torch.no_grad():
            logits_torch = model(x_torch).numpy()[0]

        logits_c = c_get_logits(lib, all_X[i])

        diff = np.abs(logits_torch - logits_c).max()
        max_logit_diff = max(max_logit_diff, diff)

        pred_torch = logits_torch.argmax()
        pred_c = logits_c.argmax()

        match_str = "OK" if pred_torch == pred_c else "MISMATCH!"
        print(f"  Sample {i}: PyTorch={logits_torch} pred={pred_torch}  "
              f"C={logits_c} pred={pred_c}  maxdiff={diff:.2e}  {match_str}")

    print(f"  Max logit difference: {max_logit_diff:.2e}")

    # ---- Step 5: Full prediction comparison ----
    print(f"\n[5] Running full prediction comparison on {n_test} test samples...")

    # PyTorch predictions
    pytorch_preds = []
    model.eval()
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X)
            preds = logits.argmax(dim=1).numpy()
            pytorch_preds.append(preds)
    pytorch_preds = np.concatenate(pytorch_preds)

    # C predictions
    c_preds = c_predict_batch(lib, all_X)

    # Compare
    match = (pytorch_preds == c_preds).sum()
    mismatch = n_test - match
    print(f"  Matching predictions: {match}/{n_test} ({match/n_test:.4%})")
    print(f"  Mismatches: {mismatch}")

    if mismatch > 0:
        mismatch_idx = np.where(pytorch_preds != c_preds)[0]
        print(f"  First few mismatches at indices: {mismatch_idx[:10]}")
        for idx in mismatch_idx[:5]:
            x_torch = torch.from_numpy(all_X[idx:idx+1])
            with torch.no_grad():
                lt = model(x_torch).numpy()[0]
            lc = c_get_logits(lib, all_X[idx])
            print(f"    idx={idx}: PyTorch logits={lt}, C logits={lc}")

    # ---- Step 6: Accuracy comparison ----
    print(f"\n[6] Accuracy comparison:")
    pytorch_acc = (pytorch_preds == all_y).mean()
    c_acc = (c_preds == all_y).mean()
    print(f"  PyTorch accuracy: {pytorch_acc:.4f} ({pytorch_acc*100:.2f}%)")
    print(f"  C compiled accuracy: {c_acc:.4f} ({c_acc*100:.2f}%)")

    # ---- Step 7: Speed benchmark ----
    print(f"\n[7] Speed benchmark...")

    # Use a subset for per-sample timing
    n_bench = min(1000, n_test)
    bench_X = np.ascontiguousarray(all_X[:n_bench], dtype=np.float32)
    bench_X_torch = torch.from_numpy(bench_X)

    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = model(bench_X_torch)
        _ = c_predict_batch(lib, bench_X)

    # PyTorch timing
    n_iters = 10
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.no_grad():
            _ = model(bench_X_torch)
    t_pytorch = (time.perf_counter() - t0) / n_iters
    pytorch_per_sample = t_pytorch / n_bench * 1e6  # microseconds

    # C timing
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = c_predict_batch(lib, bench_X)
    t_c = (time.perf_counter() - t0) / n_iters
    c_per_sample = t_c / n_bench * 1e6  # microseconds

    print(f"  Benchmark on {n_bench} samples, {n_iters} iterations each:")
    print(f"  PyTorch:    {t_pytorch*1000:.2f} ms total, {pytorch_per_sample:.1f} us/sample")
    print(f"  Compiled C: {t_c*1000:.2f} ms total, {c_per_sample:.1f} us/sample")
    print(f"  Speedup:    {t_pytorch/t_c:.1f}x")

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Non-zero weights:     {total_nz}")
    print(f"  Prediction match:     {match}/{n_test} ({match/n_test:.4%})")
    print(f"  PyTorch accuracy:     {pytorch_acc:.4f}")
    print(f"  C compiled accuracy:  {c_acc:.4f}")
    print(f"  PyTorch speed:        {pytorch_per_sample:.1f} us/sample")
    print(f"  C compiled speed:     {c_per_sample:.1f} us/sample")
    print(f"  Speedup:              {t_pytorch/t_c:.1f}x")
    print(f"  Max logit difference: {max_logit_diff:.2e}")
    print("=" * 70)


if __name__ == "__main__":
    main()
