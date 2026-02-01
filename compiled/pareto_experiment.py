#!/usr/bin/env python3
"""
Pareto Frontier: Algorithm-level optimization of sparse RNN.
4 levels of simplification trading accuracy for speed.

Level 0: Baseline sparse C (246 ops)
Level 1: Dead path elimination (remove negligible-contribution weights)
Level 2: EMA substitution (replace EMA-like units with simple formula)
Level 3: Reduced graph (keep only top-K units)
Level 4: Symbolic distillation (handcrafted trading rules)
"""
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "training"))

from config import Config
from data_fi2010 import prepare_fi2010
from train_fi2010 import MicroRNN_MC, evaluate

HIDDEN_DIM = 32
N_FEATURES = 40
N_CLASSES = 3
SEQ_LEN = 100
HORIZON = 100
BATCH_SIZE = 256
CHECKPOINT = PROJECT_ROOT / "sparsify" / "runs" / "fi2010_h32_alllayers" / "model_sparse_final.pt"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"
COMPILED_DIR = PROJECT_ROOT / "compiled"

# ======================================================================
# Utilities
# ======================================================================

def load_pytorch_model():
    config = Config(
        hidden_dim=HIDDEN_DIM, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(N_FEATURES)],
        seq_len=SEQ_LEN,
    )
    model = MicroRNN_MC(config, n_classes=N_CLASSES)
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def load_test_data():
    _, _, test_loader, info = prepare_fi2010(
        DATA_DIR, horizon=HORIZON, T=SEQ_LEN, batch_size=BATCH_SIZE, n_features=N_FEATURES,
    )
    all_X, all_y = [], []
    for X, y in test_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0), test_loader, info


def load_train_data():
    train_loader, _, _, info = prepare_fi2010(
        DATA_DIR, horizon=HORIZON, T=SEQ_LEN, batch_size=BATCH_SIZE, n_features=N_FEATURES,
    )
    all_X, all_y = [], []
    for X, y in train_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)


def compile_lib(c_source_path, lib_name):
    if platform.system() == "Darwin":
        ext = ".dylib"
        base_flags = ["-dynamiclib"]
    else:
        ext = ".so"
        base_flags = ["-shared", "-fPIC"]

    lib_path = COMPILED_DIR / f"{lib_name}{ext}"
    cmd = ["cc", "-O3", "-march=native", "-ffast-math"] + base_flags + [
        "-o", str(lib_path), str(c_source_path)
    ]
    print(f"  Compiling: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED:\n{result.stderr}")
        return None
    return lib_path


def load_c_lib(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    lib.sparse_rnn_predict.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.sparse_rnn_predict.restype = ctypes.c_int
    lib.sparse_rnn_predict_batch.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int), ctypes.c_int
    ]
    lib.sparse_rnn_predict_batch.restype = None
    lib.sparse_rnn_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
    ]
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
    # Warmup
    for _ in range(5):
        lib.sparse_rnn_predict_batch(ptr, out_ptr, n)
    # Timed
    t0 = time.perf_counter()
    for _ in range(n_iters):
        lib.sparse_rnn_predict_batch(ptr, out_ptr, n)
    elapsed = (time.perf_counter() - t0) / n_iters
    return elapsed / n * 1e6  # us/sample


def extract_weights(model):
    sd = model.state_dict()
    W_ih = sd["rnn.weight_ih_l0"].numpy()  # (32, 40)
    W_hh = sd["rnn.weight_hh_l0"].numpy()  # (32, 32)
    W_out = sd["output.weight"].numpy()     # (3, 32)
    return W_ih, W_hh, W_out


def get_nonzero(W, name="W"):
    entries = []
    rows, cols = np.nonzero(W)
    for r, c in zip(rows, cols):
        entries.append((int(r), int(c), float(W[r, c])))
    return entries


def generate_c_from_weights(nz_ih, nz_hh, nz_out, filename, hidden_dim=32):
    """Generate C source from sparse weight lists."""
    lines = []
    total = len(nz_ih) + len(nz_hh) + len(nz_out)
    lines.append(f"/* Auto-generated sparse RNN: {total} ops */")
    lines.append("#include <stdio.h>")
    lines.append("#include <stdlib.h>")
    lines.append("#include <string.h>")
    lines.append("")
    lines.append(f"#define HIDDEN_DIM {hidden_dim}")
    lines.append(f"#define INPUT_DIM {N_FEATURES}")
    lines.append(f"#define OUTPUT_DIM {N_CLASSES}")
    lines.append(f"#define SEQ_LEN {SEQ_LEN}")
    lines.append("")

    lines.append("static void rnn_step(const float *x, const float *h_prev, float *h_new) {")
    lines.append(f"    float acc[HIDDEN_DIM];")
    lines.append("    memset(acc, 0, sizeof(acc));")
    for r, c, v in nz_ih:
        lines.append(f"    acc[{r}] += {v:.8e}f * x[{c}];")
    lines.append("")
    for r, c, v in nz_hh:
        lines.append(f"    acc[{r}] += {v:.8e}f * h_prev[{c}];")
    lines.append("")
    lines.append("    for (int i = 0; i < HIDDEN_DIM; i++) {")
    lines.append("        h_new[i] = acc[i] > 0.0f ? acc[i] : 0.0f;")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    lines.append("static void output_layer(const float *h, float *logits) {")
    lines.append("    memset(logits, 0, OUTPUT_DIM * sizeof(float));")
    for r, c, v in nz_out:
        lines.append(f"    logits[{r}] += {v:.8e}f * h[{c}];")
    lines.append("}")
    lines.append("")

    # Predict, batch predict, logits functions
    lines.append("int sparse_rnn_predict(const float *input) {")
    lines.append("    float h[HIDDEN_DIM]; float h_new[HIDDEN_DIM];")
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
    lines.append("    float h[HIDDEN_DIM]; float h_new[HIDDEN_DIM]; memset(h, 0, sizeof(h));")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) { rnn_step(input + t * INPUT_DIM, h, h_new); memcpy(h, h_new, sizeof(h)); }")
    lines.append("    output_layer(h, logits_out);")
    lines.append("}")
    lines.append("")

    c_path = COMPILED_DIR / filename
    with open(c_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Generated {c_path} with {total} ops")
    return c_path


# ======================================================================
# Level 1: Dead Path Elimination
# ======================================================================

def dead_path_elimination(W_ih, W_hh, W_out, threshold=0.05):
    """Remove weights whose max path contribution is below threshold.

    Path contribution = max over all outputs of:
        |W_out[o,j]| * max_path_strength(j, weight_in_question)

    For W_ih[h,i]: direct contribution = |W_ih[h,i]| * max_reachable_output(h)
    For W_hh[h,j]: contribution = |W_hh[h,j]| * max_activation(j) * max_reachable_output(h)

    We use a simpler bound: iteratively propagate max magnitudes through W_hh.
    """
    H = W_hh.shape[0]

    # Compute max possible hidden activation magnitude through W_hh propagation
    # After many timesteps, the "influence" of unit j on unit i is bounded by
    # the spectral properties. We'll do a few iterations of power-method-like propagation.

    # Max |W_out| for each hidden unit
    out_importance = np.max(np.abs(W_out), axis=0)  # (32,)

    # Propagate backwards through W_hh: importance[j] includes how j affects important units
    # importance_j = max_i (|W_hh[i,j]| * importance_i)  (iterate a few times)
    importance = out_importance.copy()
    for _ in range(10):
        new_importance = out_importance.copy()
        for j in range(H):
            for i in range(H):
                if W_hh[i, j] != 0:
                    new_importance[j] = max(new_importance[j], abs(W_hh[i, j]) * importance[i])
        importance = new_importance

    # Now filter W_ih: keep if |W_ih[h,i]| * importance[h] >= threshold
    new_ih = W_ih.copy()
    ih_removed = 0
    for h in range(H):
        for i in range(N_FEATURES):
            if W_ih[h, i] != 0:
                contribution = abs(W_ih[h, i]) * importance[h]
                if contribution < threshold:
                    new_ih[h, i] = 0
                    ih_removed += 1

    # Filter W_hh: keep if |W_hh[i,j]| * importance[i] >= threshold
    new_hh = W_hh.copy()
    hh_removed = 0
    for i in range(H):
        for j in range(H):
            if W_hh[i, j] != 0:
                contribution = abs(W_hh[i, j]) * importance[i]
                if contribution < threshold:
                    new_hh[i, j] = 0
                    hh_removed += 1

    # Filter W_out: keep if |W_out[o,h]| >= threshold (direct)
    new_out = W_out.copy()
    out_removed = 0
    for o in range(N_CLASSES):
        for h in range(H):
            if W_out[o, h] != 0:
                if abs(W_out[o, h]) < threshold:
                    new_out[o, h] = 0
                    out_removed += 1

    total_removed = ih_removed + hh_removed + out_removed
    total_remaining = np.count_nonzero(new_ih) + np.count_nonzero(new_hh) + np.count_nonzero(new_out)
    print(f"  Threshold {threshold}: removed {total_removed} weights, {total_remaining} remaining")
    print(f"    W_ih: {ih_removed} removed, W_hh: {hh_removed} removed, W_out: {out_removed} removed")

    return new_ih, new_hh, new_out


# ======================================================================
# Level 2: EMA Substitution
# ======================================================================

def ema_substitution(W_ih, W_hh, W_out):
    """Replace EMA-like units with pure EMA computation.

    Units 24 and 26 are confirmed EMAs (r>0.92).
    Unit 6 also has EMA-like behavior.

    For EMA units, we keep only:
    - Self-loop (diagonal of W_hh)
    - Direct inputs from W_ih
    We remove all W_hh cross-connections TO these units (except self-loop).
    """
    ema_units = [24, 26, 6]

    new_hh = W_hh.copy()
    removed = 0

    for u in ema_units:
        for j in range(HIDDEN_DIM):
            if j != u and new_hh[u, j] != 0:
                removed += 1
                new_hh[u, j] = 0.0

    total = np.count_nonzero(W_ih) + np.count_nonzero(new_hh) + np.count_nonzero(W_out)
    print(f"  EMA substitution: removed {removed} cross-connections to units {ema_units}")
    print(f"  Total ops: {total}")

    return W_ih.copy(), new_hh, W_out.copy()


# ======================================================================
# Level 3: Reduced Graph (unit pruning)
# ======================================================================

def reduced_graph(W_ih, W_hh, W_out, K=16):
    """Keep only top-K hidden units by output importance."""
    # Score each unit by max |W_out| contribution + ablation proxy
    out_score = np.max(np.abs(W_out), axis=0)  # (32,)

    # Also consider recurrent connectivity (hub score)
    hh_out_degree = np.sum(np.abs(W_hh), axis=0)  # how much unit j is read by others
    hh_in_degree = np.sum(np.abs(W_hh), axis=1)   # how much unit i reads from others

    # Combined score
    score = out_score + 0.3 * hh_out_degree + 0.1 * hh_in_degree

    # Keep top K
    top_units = np.argsort(score)[::-1][:K]
    top_units = sorted(top_units)
    print(f"  Keeping {K} units: {top_units}")

    # Create mapping old -> new
    old_to_new = {old: new for new, old in enumerate(top_units)}

    # Filter and remap
    new_ih = np.zeros((K, N_FEATURES), dtype=np.float32)
    new_hh = np.zeros((K, K), dtype=np.float32)
    new_out = np.zeros((N_CLASSES, K), dtype=np.float32)

    for new_idx, old_idx in enumerate(top_units):
        new_ih[new_idx, :] = W_ih[old_idx, :]
        new_out[:, new_idx] = W_out[:, old_idx]
        for new_j, old_j in enumerate(top_units):
            new_hh[new_idx, new_j] = W_hh[old_idx, old_j]

    total = np.count_nonzero(new_ih) + np.count_nonzero(new_hh) + np.count_nonzero(new_out)
    print(f"  Total ops after reduction: {total}")

    return new_ih, new_hh, new_out, K


# ======================================================================
# Level 4: Symbolic Distillation
# ======================================================================

def generate_symbolic_c(params, filename="level4_symbolic.c"):
    """Generate C code for the symbolic trading rule."""
    # params dict has: ema_decays (3), imbalance_weights (5), momentum_weights (2),
    # thresholds for up/down, class weights

    lines = []
    lines.append("/* Symbolic distillation: handcrafted trading rules */")
    lines.append("#include <string.h>")
    lines.append("")
    lines.append(f"#define INPUT_DIM {N_FEATURES}")
    lines.append(f"#define OUTPUT_DIM {N_CLASSES}")
    lines.append(f"#define SEQ_LEN {SEQ_LEN}")
    lines.append("")

    # Feature indices in FI-2010 (40 features, 10 levels x 4: ask_p, ask_v, bid_p, bid_v)
    # Row 0: ask_price_1, Row 1: ask_vol_1, Row 2: bid_price_1, Row 3: bid_vol_1
    # Row 4: ask_price_2, Row 5: ask_vol_2, Row 6: bid_price_2, Row 7: bid_vol_2
    # ... pattern repeats for 10 levels

    ed = params["ema_decays"]
    iw = params["imb_weights"]
    mw = params["mom_weights"]
    ow = params["out_weights"]  # (3, n_signals)

    lines.append("int sparse_rnn_predict(const float *input) {")
    lines.append("    /* State: 3 EMAs of volume imbalance, 1 price EMA, 1 change detector */")
    lines.append(f"    float ema_imb1 = 0.0f;  /* fast EMA of bid-ask volume imbalance */")
    lines.append(f"    float ema_imb2 = 0.0f;  /* medium EMA */")
    lines.append(f"    float ema_imb3 = 0.0f;  /* slow EMA */")
    lines.append(f"    float ema_price = 0.0f; /* EMA of mid-price proxy */")
    lines.append(f"    float prev_imb = 0.0f;  /* for change detection */")
    lines.append(f"    float change_det = 0.0f;")
    lines.append("")
    lines.append(f"    float d1 = {ed[0]:.6f}f, a1 = {1-ed[0]:.6f}f;")
    lines.append(f"    float d2 = {ed[1]:.6f}f, a2 = {1-ed[1]:.6f}f;")
    lines.append(f"    float d3 = {ed[2]:.6f}f, a3 = {1-ed[2]:.6f}f;")
    lines.append(f"    float dp = {params['price_decay']:.6f}f, ap = {1-params['price_decay']:.6f}f;")
    lines.append(f"    float cd = {params['change_decay']:.6f}f;")
    lines.append("")
    lines.append("    for (int t = 0; t < SEQ_LEN; t++) {")
    lines.append("        const float *x = input + t * INPUT_DIM;")
    lines.append("")
    lines.append("        /* Volume imbalance across levels */")
    # bid_vol - ask_vol at each level
    lines.append("        float imb = 0.0f;")
    for lev in range(5):
        ask_v = lev * 4 + 1
        bid_v = lev * 4 + 3
        lines.append(f"        imb += {iw[lev]:.6f}f * (x[{bid_v}] - x[{ask_v}]);")
    lines.append("")
    lines.append("        /* Price proxy: mid = (ask_p_0 + bid_p_0) / 2 */")
    lines.append("        float mid = 0.5f * (x[0] + x[2]);")
    lines.append("")
    lines.append("        /* Update EMAs */")
    lines.append("        ema_imb1 = d1 * ema_imb1 + a1 * imb;")
    lines.append("        ema_imb2 = d2 * ema_imb2 + a2 * imb;")
    lines.append("        ema_imb3 = d3 * ema_imb3 + a3 * imb;")
    lines.append("        ema_price = dp * ema_price + ap * mid;")
    lines.append("")
    lines.append("        /* Change detector: abs change in imbalance */")
    lines.append("        change_det = cd * change_det + (imb - prev_imb) * (imb - prev_imb);")
    lines.append("        prev_imb = imb;")
    lines.append("    }")
    lines.append("")
    lines.append("    /* Momentum: current price - EMA (positive = went up) */")
    lines.append("    const float *xlast = input + (SEQ_LEN - 1) * INPUT_DIM;")
    lines.append("    float mid_last = 0.5f * (xlast[0] + xlast[2]);")
    lines.append("    float momentum = mid_last - ema_price;")
    lines.append("")
    lines.append("    /* Compute signals vector */")
    lines.append(f"    float signals[7];")
    lines.append("    signals[0] = ema_imb1;")
    lines.append("    signals[1] = ema_imb2;")
    lines.append("    signals[2] = ema_imb3;")
    lines.append("    signals[3] = momentum;")
    lines.append("    signals[4] = change_det;")
    lines.append("    signals[5] = ema_imb1 - ema_imb3;  /* imbalance trend */")
    lines.append("    signals[6] = 1.0f;  /* bias */")
    lines.append("")

    # Linear combination for logits
    lines.append("    float logits[3] = {0.0f, 0.0f, 0.0f};")
    for o in range(3):
        for s in range(7):
            if abs(ow[o][s]) > 1e-8:
                lines.append(f"    logits[{o}] += {ow[o][s]:.6f}f * signals[{s}];")
    lines.append("")
    lines.append("    int best = 0;")
    lines.append("    for (int i = 1; i < 3; i++) { if (logits[i] > logits[best]) best = i; }")
    lines.append("    return best;")
    lines.append("}")
    lines.append("")
    lines.append("void sparse_rnn_predict_batch(const float *input, int *out, int n_samples) {")
    lines.append("    for (int s = 0; s < n_samples; s++) out[s] = sparse_rnn_predict(input + s * SEQ_LEN * INPUT_DIM);")
    lines.append("}")
    lines.append("")
    lines.append("void sparse_rnn_logits(const float *input, float *logits_out) {")
    lines.append("    /* Not fully implemented - just predict */")
    lines.append("    logits_out[0] = 0; logits_out[1] = 0; logits_out[2] = 0;")
    lines.append("    int p = sparse_rnn_predict(input);")
    lines.append("    logits_out[p] = 1.0f;")
    lines.append("}")
    lines.append("")

    c_path = COMPILED_DIR / filename
    with open(c_path, "w") as f:
        f.write("\n".join(lines))
    return c_path


def simulate_symbolic_vec(X, params_vec):
    """Vectorized symbolic model simulation."""
    n = X.shape[0]
    ed = np.clip(params_vec[:3], 0.0, 0.999)
    price_decay = np.clip(params_vec[3], 0.0, 0.999)
    change_decay = np.clip(params_vec[4], 0.0, 0.999)
    iw = params_vec[5:10]
    ow = params_vec[10:].reshape(3, 7)

    # Compute imbalance per timestep: (n, T)
    imb = np.zeros((n, SEQ_LEN), dtype=np.float64)
    for lev in range(5):
        bid_v = lev * 4 + 3
        ask_v = lev * 4 + 1
        imb += iw[lev] * (X[:, :, bid_v] - X[:, :, ask_v])

    mid = 0.5 * (X[:, :, 0] + X[:, :, 2])

    # Run EMAs sequentially over time
    ema1 = np.zeros(n, dtype=np.float64)
    ema2 = np.zeros(n, dtype=np.float64)
    ema3 = np.zeros(n, dtype=np.float64)
    ema_p = np.zeros(n, dtype=np.float64)
    prev = np.zeros(n, dtype=np.float64)
    chg = np.zeros(n, dtype=np.float64)

    for t in range(SEQ_LEN):
        ema1 = ed[0] * ema1 + (1 - ed[0]) * imb[:, t]
        ema2 = ed[1] * ema2 + (1 - ed[1]) * imb[:, t]
        ema3 = ed[2] * ema3 + (1 - ed[2]) * imb[:, t]
        ema_p = price_decay * ema_p + (1 - price_decay) * mid[:, t]
        chg = change_decay * chg + (imb[:, t] - prev) ** 2
        prev = imb[:, t].copy()

    momentum = mid[:, -1] - ema_p

    signals = np.stack([
        ema1, ema2, ema3, momentum, chg,
        ema1 - ema3,
        np.ones(n)
    ], axis=1)  # (n, 7)

    logits = signals @ ow.T  # (n, 3)
    return logits, signals


def fit_symbolic_model(train_X, train_y, test_X, test_y):
    """Fit the symbolic model using a two-stage approach:
    1. Fix EMA/decay params to values inspired by interpretability
    2. Fit output weights with logistic regression on signals
    """
    from scipy.optimize import minimize

    n_train = min(len(train_y), 10000)
    idx = np.random.RandomState(42).choice(len(train_y), n_train, replace=False)
    sub_X = train_X[idx]
    sub_y = train_y[idx]

    # Stage 1: Search over structural params (5 decays + 5 imb weights = 10 params)
    # Then solve for output weights via logistic regression
    def eval_structural(struct_params):
        """Given structural params, fit linear head and return CE loss."""
        full_params = np.concatenate([struct_params, np.zeros(21)])
        _, signals = simulate_symbolic_vec(sub_X, full_params)

        # Fit logistic regression on signals
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=200, C=1.0, multi_class='multinomial', solver='lbfgs')
        # Check for nan/inf
        if not np.all(np.isfinite(signals)):
            return 10.0, None
        lr.fit(signals, sub_y)
        probs = lr.predict_proba(signals)
        probs = np.clip(probs, 1e-7, 1.0)
        ce = -np.mean(np.log(probs[np.arange(len(sub_y)), sub_y]))
        return ce, lr

    # Grid search over structural params inspired by interpretability
    best_ce = 100.0
    best_struct = None
    best_lr_model = None

    # Interpretability tells us: unit 24 decay=0.865, unit 26 decay=0.876, unit 10 decay=-0.838 (osc)
    # We search around these values
    decay_options = [
        [0.7, 0.87, 0.95],  # fast, medium, slow EMA
        [0.6, 0.85, 0.93],
        [0.8, 0.90, 0.97],
        [0.5, 0.80, 0.96],
        [0.75, 0.88, 0.94],
    ]
    price_decay_options = [0.93, 0.95, 0.97, 0.99]
    change_decay_options = [0.5, 0.7, 0.85]

    # imbalance weight options: focus on level 0 (most important per interpretability)
    imb_options = [
        [1.0, 0.5, 0.25, 0.1, 0.05],
        [1.0, 0.3, 0.1, 0.0, 0.0],
        [1.0, 0.7, 0.4, 0.2, 0.1],
        [1.0, 1.0, 0.5, 0.25, 0.1],
    ]

    print("  Grid searching structural parameters...")
    n_tried = 0
    for decays in decay_options:
        for pd in price_decay_options:
            for cd in change_decay_options:
                for iw in imb_options:
                    struct = np.array(decays + [pd, cd] + iw)
                    ce, lr_model = eval_structural(struct)
                    n_tried += 1
                    if ce < best_ce:
                        best_ce = ce
                        best_struct = struct
                        best_lr_model = lr_model

    print(f"  Tried {n_tried} combinations, best CE: {best_ce:.4f}")
    print(f"  Best structural params: decays={best_struct[:3]}, price_d={best_struct[3]:.2f}, change_d={best_struct[4]:.2f}")
    print(f"  Imbalance weights: {best_struct[5:10]}")

    # Extract output weights from logistic regression
    # lr has coef_ (3, 7) and intercept_ (3,) -- but we use bias as signal[6]=1.0
    ow = best_lr_model.coef_.copy()  # (3, 7)
    # Add intercept to the bias signal column
    ow[:, 6] += best_lr_model.intercept_

    # Test accuracy
    full_params = np.concatenate([best_struct, ow.flatten()])
    logits, _ = simulate_symbolic_vec(test_X, full_params)
    preds = np.argmax(logits, axis=1)
    test_acc = np.mean(preds == test_y)
    print(f"  Test accuracy: {test_acc:.4f}")

    # Train accuracy
    logits_tr, _ = simulate_symbolic_vec(sub_X, full_params)
    preds_tr = np.argmax(logits_tr, axis=1)
    train_acc = np.mean(preds_tr == sub_y)
    print(f"  Train accuracy: {train_acc:.4f}")

    params = {
        "ema_decays": best_struct[:3].tolist(),
        "price_decay": float(best_struct[3]),
        "change_decay": float(best_struct[4]),
        "imb_weights": best_struct[5:10].tolist(),
        "mom_weights": [1.0, 1.0],
        "out_weights": ow.tolist(),
    }

    return params, test_acc


# ======================================================================
# Main
# ======================================================================

def main():
    print("=" * 70)
    print("PARETO FRONTIER: Algorithm-Level Sparse RNN Optimization")
    print("=" * 70)

    results = []

    # Load model and data
    print("\n[Setup] Loading model and data...")
    model = load_pytorch_model()
    W_ih, W_hh, W_out = extract_weights(model)
    print(f"  W_ih: {np.count_nonzero(W_ih)} nz, W_hh: {np.count_nonzero(W_hh)} nz, W_out: {np.count_nonzero(W_out)} nz")

    test_X, test_y, test_loader, info = load_test_data()
    n_test = len(test_y)
    n_bench = min(5000, n_test)
    bench_X = np.ascontiguousarray(test_X[:n_bench], dtype=np.float32)
    print(f"  Test samples: {n_test}, Benchmark samples: {n_bench}")

    # ----------------------------------------------------------------
    # Level 0: Baseline
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Level 0] Baseline sparse C (246 ops)")
    print("=" * 70)

    lib_path = compile_lib(COMPILED_DIR / "sparse_rnn.c", "level0_baseline")
    lib0 = load_c_lib(lib_path)
    preds0 = c_predict_batch(lib0, test_X)
    acc0 = np.mean(preds0 == test_y) * 100
    us0 = benchmark_c(lib0, bench_X)
    print(f"  Accuracy: {acc0:.2f}%")
    print(f"  Speed: {us0:.2f} us/sample")
    results.append({
        "name": "L0: Baseline (246 ops)",
        "level": 0,
        "accuracy": round(acc0, 2),
        "us_per_sample": round(us0, 3),
        "ops_per_timestep": 246,
    })

    # ----------------------------------------------------------------
    # PyTorch dense baseline
    # ----------------------------------------------------------------
    print("\n[PyTorch] Dense model timing...")
    bench_torch = torch.from_numpy(bench_X)
    # warmup
    for _ in range(3):
        with torch.no_grad():
            model(bench_torch)
    t0 = time.perf_counter()
    n_iters = 20
    for _ in range(n_iters):
        with torch.no_grad():
            model(bench_torch)
    t_pt = (time.perf_counter() - t0) / n_iters
    us_pt = t_pt / n_bench * 1e6

    # PyTorch accuracy
    pt_preds = []
    with torch.no_grad():
        for X, y in test_loader:
            pt_preds.append(model(X).argmax(dim=1).numpy())
    pt_preds = np.concatenate(pt_preds)
    acc_pt = np.mean(pt_preds == test_y) * 100
    print(f"  PyTorch accuracy: {acc_pt:.2f}%, speed: {us_pt:.2f} us/sample")

    # ----------------------------------------------------------------
    # Level 1: Dead Path Elimination (multiple thresholds)
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Level 1] Dead Path Elimination")
    print("=" * 70)

    best_l1 = None
    for thresh in [0.01, 0.05, 0.1, 0.2]:
        print(f"\n  --- Threshold: {thresh} ---")
        new_ih, new_hh, new_out = dead_path_elimination(W_ih, W_hh, W_out, threshold=thresh)

        nz_ih = get_nonzero(new_ih)
        nz_hh = get_nonzero(new_hh)
        nz_out = get_nonzero(new_out)
        total_ops = len(nz_ih) + len(nz_hh) + len(nz_out)

        c_path = generate_c_from_weights(nz_ih, nz_hh, nz_out, f"level1_t{thresh}.c")
        lib_path = compile_lib(c_path, f"level1_t{thresh}")
        if lib_path is None:
            continue
        lib = load_c_lib(lib_path)

        preds = c_predict_batch(lib, test_X)
        acc = np.mean(preds == test_y) * 100
        us = benchmark_c(lib, bench_X)
        print(f"  Accuracy: {acc:.2f}%, Speed: {us:.2f} us/sample, Ops: {total_ops}")

        entry = {
            "name": f"L1: Dead paths (t={thresh})",
            "level": 1,
            "accuracy": round(acc, 2),
            "us_per_sample": round(us, 3),
            "ops_per_timestep": total_ops,
            "threshold": thresh,
        }
        results.append(entry)

        if best_l1 is None or acc > best_l1["accuracy"]:
            best_l1 = entry

    # ----------------------------------------------------------------
    # Level 2: EMA Substitution
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Level 2] EMA Substitution")
    print("=" * 70)

    new_ih, new_hh, new_out = ema_substitution(W_ih, W_hh, W_out)
    nz_ih = get_nonzero(new_ih)
    nz_hh = get_nonzero(new_hh)
    nz_out = get_nonzero(new_out)
    total_ops = len(nz_ih) + len(nz_hh) + len(nz_out)

    c_path = generate_c_from_weights(nz_ih, nz_hh, nz_out, "level2_ema.c")
    lib_path = compile_lib(c_path, "level2_ema")
    lib2 = load_c_lib(lib_path)
    preds2 = c_predict_batch(lib2, test_X)
    acc2 = np.mean(preds2 == test_y) * 100
    us2 = benchmark_c(lib2, bench_X)
    print(f"  Accuracy: {acc2:.2f}%, Speed: {us2:.2f} us/sample, Ops: {total_ops}")
    results.append({
        "name": f"L2: EMA substitution ({total_ops} ops)",
        "level": 2,
        "accuracy": round(acc2, 2),
        "us_per_sample": round(us2, 3),
        "ops_per_timestep": total_ops,
    })

    # Also combine L1+L2
    print("\n  --- L2 + Dead path elimination (t=0.05) ---")
    ema_ih, ema_hh, ema_out = ema_substitution(W_ih, W_hh, W_out)
    combined_ih, combined_hh, combined_out = dead_path_elimination(ema_ih, ema_hh, ema_out, threshold=0.05)
    nz_ih = get_nonzero(combined_ih)
    nz_hh = get_nonzero(combined_hh)
    nz_out = get_nonzero(combined_out)
    total_ops = len(nz_ih) + len(nz_hh) + len(nz_out)

    c_path = generate_c_from_weights(nz_ih, nz_hh, nz_out, "level2_combined.c")
    lib_path = compile_lib(c_path, "level2_combined")
    lib2c = load_c_lib(lib_path)
    preds2c = c_predict_batch(lib2c, test_X)
    acc2c = np.mean(preds2c == test_y) * 100
    us2c = benchmark_c(lib2c, bench_X)
    print(f"  Accuracy: {acc2c:.2f}%, Speed: {us2c:.2f} us/sample, Ops: {total_ops}")
    results.append({
        "name": f"L2+L1: EMA+deadpath ({total_ops} ops)",
        "level": 2,
        "accuracy": round(acc2c, 2),
        "us_per_sample": round(us2c, 3),
        "ops_per_timestep": total_ops,
    })

    # ----------------------------------------------------------------
    # Level 3: Reduced Graph
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Level 3] Reduced Graph (unit pruning)")
    print("=" * 70)

    for K in [16, 12, 8]:
        print(f"\n  --- K={K} units ---")
        new_ih, new_hh, new_out, hdim = reduced_graph(W_ih, W_hh, W_out, K=K)

        nz_ih = get_nonzero(new_ih)
        nz_hh = get_nonzero(new_hh)
        nz_out = get_nonzero(new_out)
        total_ops = len(nz_ih) + len(nz_hh) + len(nz_out)

        c_path = generate_c_from_weights(nz_ih, nz_hh, nz_out, f"level3_k{K}.c", hidden_dim=K)
        lib_path = compile_lib(c_path, f"level3_k{K}")
        if lib_path is None:
            continue
        lib = load_c_lib(lib_path)

        preds = c_predict_batch(lib, test_X)
        acc = np.mean(preds == test_y) * 100
        us = benchmark_c(lib, bench_X)
        print(f"  Accuracy: {acc:.2f}%, Speed: {us:.2f} us/sample, Ops: {total_ops}")
        results.append({
            "name": f"L3: Reduced K={K} ({total_ops} ops)",
            "level": 3,
            "accuracy": round(acc, 2),
            "us_per_sample": round(us, 3),
            "ops_per_timestep": total_ops,
            "K": K,
        })

    # ----------------------------------------------------------------
    # Level 4: Symbolic Distillation
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[Level 4] Symbolic Distillation")
    print("=" * 70)

    # Load training data for fitting
    print("  Loading training data...")
    train_X, train_y = load_train_data()

    params, sym_acc_np = fit_symbolic_model(train_X, train_y, test_X, test_y)

    # Generate and compile C
    c_path = generate_symbolic_c(params, "level4_symbolic.c")
    lib_path = compile_lib(c_path, "level4_symbolic")
    lib4 = load_c_lib(lib_path)

    preds4 = c_predict_batch(lib4, test_X)
    acc4 = np.mean(preds4 == test_y) * 100
    us4 = benchmark_c(lib4, bench_X)
    print(f"  C Accuracy: {acc4:.2f}%, Speed: {us4:.2f} us/sample")

    results.append({
        "name": f"L4: Symbolic (~15 ops)",
        "level": 4,
        "accuracy": round(acc4, 2),
        "us_per_sample": round(us4, 3),
        "ops_per_timestep": 15,
        "params": params,
    })

    # ----------------------------------------------------------------
    # Add reference points
    # ----------------------------------------------------------------
    results.append({
        "name": "PyTorch (dense sparse)",
        "level": -1,
        "accuracy": round(acc_pt, 2),
        "us_per_sample": round(us_pt, 2),
        "ops_per_timestep": 246,
        "reference": True,
    })

    results.append({
        "name": "Random baseline",
        "level": -2,
        "accuracy": 33.3,
        "us_per_sample": 0.01,
        "ops_per_timestep": 0,
        "reference": True,
    })

    # ----------------------------------------------------------------
    # Save results
    # ----------------------------------------------------------------
    results_path = COMPILED_DIR / "pareto_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # ----------------------------------------------------------------
    # Print summary table
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Name':45s} {'Acc%':>7s} {'us/samp':>9s} {'Ops':>6s}")
    print("-" * 70)
    for r in sorted(results, key=lambda x: -x["accuracy"]):
        print(f"{r['name']:45s} {r['accuracy']:7.2f} {r['us_per_sample']:9.3f} {r['ops_per_timestep']:6d}")

    # ----------------------------------------------------------------
    # Generate Pareto frontier plot
    # ----------------------------------------------------------------
    print("\n[Plot] Generating Pareto frontier...")
    generate_pareto_plot(results)

    print("\nDone!")


def generate_pareto_plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Color map by level
    colors = {
        -2: "gray",
        -1: "black",
        0: "#1f77b4",
        1: "#ff7f0e",
        2: "#2ca02c",
        3: "#d62728",
        4: "#9467bd",
    }
    markers = {
        -2: "x",
        -1: "s",
        0: "o",
        1: "^",
        2: "D",
        3: "v",
        4: "*",
    }

    # Plot each point
    for r in results:
        level = r["level"]
        c = colors.get(level, "gray")
        m = markers.get(level, "o")
        sz = 150 if level >= 0 else 100

        ax.scatter(r["us_per_sample"], r["accuracy"], c=c, marker=m, s=sz, zorder=5,
                   edgecolors="black", linewidth=0.5)

        # Label
        offset_x = 0.05
        offset_y = 0.5
        if r["level"] == -2:
            offset_x = 0.02
            offset_y = 1.0
        elif r["level"] == -1:
            offset_x = 0.1
            offset_y = -1.0

        ax.annotate(r["name"], (r["us_per_sample"], r["accuracy"]),
                    xytext=(8, 6), textcoords="offset points",
                    fontsize=7, alpha=0.9)

    # Compute and draw Pareto frontier
    # A point is Pareto optimal if no other point has both higher accuracy AND lower speed
    points = [(r["us_per_sample"], r["accuracy"], r["name"]) for r in results]
    # Sort by speed (ascending)
    points.sort(key=lambda x: x[0])

    pareto = []
    max_acc = -1
    for speed, acc, name in points:
        if acc > max_acc:
            pareto.append((speed, acc))
            max_acc = acc

    if len(pareto) > 1:
        pareto_x = [p[0] for p in pareto]
        pareto_y = [p[1] for p in pareto]
        ax.plot(pareto_x, pareto_y, "k--", alpha=0.4, linewidth=1.5, label="Pareto frontier")

    ax.set_xlabel("Latency (us/sample)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Sparse RNN: Accuracy vs Speed Pareto Frontier\n(Algorithm-level optimizations)", fontsize=13)
    ax.set_xscale("log")

    # Add grid
    ax.grid(True, alpha=0.3)
    ax.set_ylim(30, max(r["accuracy"] for r in results) + 3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="x", color="gray", linestyle="None", markersize=8, label="Random baseline"),
        Line2D([0], [0], marker="s", color="black", linestyle="None", markersize=8, label="PyTorch reference"),
        Line2D([0], [0], marker="o", color="#1f77b4", linestyle="None", markersize=8, label="L0: Baseline"),
        Line2D([0], [0], marker="^", color="#ff7f0e", linestyle="None", markersize=8, label="L1: Dead path elim"),
        Line2D([0], [0], marker="D", color="#2ca02c", linestyle="None", markersize=8, label="L2: EMA substitution"),
        Line2D([0], [0], marker="v", color="#d62728", linestyle="None", markersize=8, label="L3: Reduced graph"),
        Line2D([0], [0], marker="*", color="#9467bd", linestyle="None", markersize=10, label="L4: Symbolic"),
        Line2D([0], [0], linestyle="--", color="black", alpha=0.4, label="Pareto frontier"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    out_path = COMPILED_DIR / "pareto_frontier.png"
    fig.savefig(out_path, dpi=150)
    print(f"  Saved to {out_path}")
    plt.close()


if __name__ == "__main__":
    main()
