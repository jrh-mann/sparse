"""
General-purpose verification: compare PyTorch model output vs compiled C library.

Works for any model architecture by using ctypes to load the compiled .dylib/.so.
"""

import ctypes
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def compile_shared_library(c_source: str, output_path: str = None) -> Path:
    """Compile a C source file into a shared library."""
    c_path = Path(c_source)
    if platform.system() == "Darwin":
        ext = ".dylib"
        extra_flags = ["-dynamiclib"]
    else:
        ext = ".so"
        extra_flags = ["-shared", "-fPIC"]

    if output_path is None:
        output_path = c_path.with_suffix(ext)
    else:
        output_path = Path(output_path)

    # Check if the C source uses Accelerate framework
    with open(str(c_path), 'r') as f:
        c_source_text = f.read(2000)  # Read first 2KB to check for includes
    uses_accelerate = '#include <Accelerate/Accelerate.h>' in c_source_text

    cmd = [
        "cc", "-O3", "-march=native", "-ffast-math",
    ] + extra_flags + [
        "-o", str(output_path), str(c_path),
        "-lm",  # link math library
    ]

    # Add Accelerate framework on macOS if needed
    if platform.system() == "Darwin" and uses_accelerate:
        cmd.extend(["-framework", "Accelerate"])
    print(f"Compiling: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Compilation FAILED:\n{result.stderr}")
        raise RuntimeError(f"Compilation failed: {result.stderr}")
    print(f"Compiled: {output_path}")
    return output_path


def load_library(lib_path: str, arch: str = "rnn"):
    """Load compiled shared library and set up ctypes signatures."""
    lib = ctypes.CDLL(str(lib_path))

    if arch in ("rnn", "transformer"):
        # int predict(const float *input)
        lib.predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.predict.restype = ctypes.c_int

        # void predict_batch(const float *input, int *out, int n_samples)
        lib.predict_batch.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.predict_batch.restype = None

        # void predict_logits(const float *input, float *logits_out)
        lib.predict_logits.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.predict_logits.restype = None

    return lib


def c_predict_batch(lib, inputs_np: np.ndarray) -> np.ndarray:
    """Run C batch prediction. inputs_np: (N, ...) float32."""
    n = inputs_np.shape[0]
    flat = np.ascontiguousarray(inputs_np.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    out = np.zeros(n, dtype=np.int32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    lib.predict_batch(input_ptr, out_ptr, n)
    return out


def c_get_logits(lib, input_np: np.ndarray, n_classes: int) -> np.ndarray:
    """Get raw logits for a single sample."""
    flat = np.ascontiguousarray(input_np.reshape(-1), dtype=np.float32)
    input_ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    logits = np.zeros(n_classes, dtype=np.float32)
    logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    lib.predict_logits(input_ptr, logits_ptr)
    return logits


def verify_compiled(
    model: torch.nn.Module,
    lib_path: str,
    test_inputs: np.ndarray,
    test_labels: Optional[np.ndarray] = None,
    arch: str = "rnn",
    n_classes: int = 3,
    n_logit_samples: int = 10,
    n_bench_samples: int = 1000,
    n_bench_iters: int = 10,
) -> dict:
    """
    Verify a compiled C library matches a PyTorch model.

    Args:
        model: PyTorch model (eval mode)
        lib_path: path to compiled .dylib/.so
        test_inputs: numpy array of test inputs, shape (N, ...)
        test_labels: optional labels for accuracy comparison
        arch: architecture type
        n_classes: number of output classes
        n_logit_samples: how many samples to compare logits
        n_bench_samples: samples to use for speed benchmark
        n_bench_iters: benchmark iterations

    Returns:
        dict with verification results
    """
    print("=" * 70)
    print(f"VERIFICATION: PyTorch vs Compiled C ({arch})")
    print("=" * 70)

    # Load C library
    lib = load_library(lib_path, arch)

    n_test = len(test_inputs)
    model.eval()

    # ---- Logit comparison ----
    print(f"\n[1] Comparing logits ({min(n_logit_samples, n_test)} samples)...")
    max_logit_diff = 0.0
    logit_mismatches = 0

    for i in range(min(n_logit_samples, n_test)):
        x_torch = torch.from_numpy(test_inputs[i:i+1]).float()
        with torch.no_grad():
            logits_torch = model(x_torch).numpy()[0]

        logits_c = c_get_logits(lib, test_inputs[i], n_classes)

        diff = np.abs(logits_torch - logits_c).max()
        max_logit_diff = max(max_logit_diff, diff)

        pred_torch = logits_torch.argmax()
        pred_c = logits_c.argmax()

        match_str = "OK" if pred_torch == pred_c else "MISMATCH"
        if pred_torch != pred_c:
            logit_mismatches += 1

        print(f"  [{i}] PyTorch={logits_torch} C={logits_c} diff={diff:.2e} {match_str}")

    print(f"  Max logit difference: {max_logit_diff:.2e}")

    # ---- Full prediction comparison ----
    print(f"\n[2] Full prediction comparison ({n_test} samples)...")

    # PyTorch predictions
    pytorch_preds = []
    batch_size = 256
    with torch.no_grad():
        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            x = torch.from_numpy(test_inputs[start:end]).float()
            preds = model(x).argmax(dim=1).numpy()
            pytorch_preds.append(preds)
    pytorch_preds = np.concatenate(pytorch_preds)

    # C predictions
    c_preds = c_predict_batch(lib, test_inputs)

    match = (pytorch_preds == c_preds).sum()
    mismatch = n_test - match
    print(f"  Match: {match}/{n_test} ({match/n_test*100:.2f}%)")

    if mismatch > 0:
        mismatch_idx = np.where(pytorch_preds != c_preds)[0][:5]
        for idx in mismatch_idx:
            x_torch = torch.from_numpy(test_inputs[idx:idx+1]).float()
            with torch.no_grad():
                lt = model(x_torch).numpy()[0]
            lc = c_get_logits(lib, test_inputs[idx], n_classes)
            print(f"    idx={idx}: PyTorch={lt} C={lc} diff={np.abs(lt-lc).max():.2e}")

    # ---- Accuracy ----
    results = {
        "match_rate": match / n_test,
        "mismatches": int(mismatch),
        "max_logit_diff": float(max_logit_diff),
    }

    if test_labels is not None:
        pytorch_acc = (pytorch_preds == test_labels).mean()
        c_acc = (c_preds == test_labels).mean()
        print(f"\n[3] Accuracy:")
        print(f"  PyTorch: {pytorch_acc:.4f}")
        print(f"  C:       {c_acc:.4f}")
        results["pytorch_accuracy"] = float(pytorch_acc)
        results["c_accuracy"] = float(c_acc)

    # ---- Speed benchmark ----
    n_bench = min(n_bench_samples, n_test)
    bench_X = np.ascontiguousarray(test_inputs[:n_bench], dtype=np.float32)
    bench_X_torch = torch.from_numpy(bench_X).float()

    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = model(bench_X_torch)
        _ = c_predict_batch(lib, bench_X)

    # PyTorch timing
    t0 = time.perf_counter()
    for _ in range(n_bench_iters):
        with torch.no_grad():
            _ = model(bench_X_torch)
    t_pytorch = (time.perf_counter() - t0) / n_bench_iters

    # C timing
    t0 = time.perf_counter()
    for _ in range(n_bench_iters):
        _ = c_predict_batch(lib, bench_X)
    t_c = (time.perf_counter() - t0) / n_bench_iters

    pytorch_us = t_pytorch / n_bench * 1e6
    c_us = t_c / n_bench * 1e6
    speedup = t_pytorch / max(t_c, 1e-12)

    print(f"\n[4] Speed ({n_bench} samples, {n_bench_iters} iters):")
    print(f"  PyTorch: {t_pytorch*1000:.2f} ms ({pytorch_us:.1f} us/sample)")
    print(f"  C:       {t_c*1000:.2f} ms ({c_us:.1f} us/sample)")
    print(f"  Speedup: {speedup:.1f}x")

    results["pytorch_us_per_sample"] = pytorch_us
    results["c_us_per_sample"] = c_us
    results["speedup"] = speedup

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"  Match rate:      {match}/{n_test} ({match/n_test*100:.2f}%)")
    print(f"  Max logit diff:  {max_logit_diff:.2e}")
    print(f"  Speedup:         {speedup:.1f}x")
    print(f"{'=' * 70}")

    return results
