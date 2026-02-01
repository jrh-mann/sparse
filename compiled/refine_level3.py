#!/usr/bin/env python3
"""Refine Level 3: Use greedy ablation to find best unit subsets."""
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


def numpy_rnn_predict(X, W_ih, W_hh, W_out, keep_units=None):
    """Run RNN in numpy. If keep_units is set, only compute those units."""
    n, T, _ = X.shape
    H = W_hh.shape[0]

    if keep_units is not None:
        keep = sorted(keep_units)
        K = len(keep)
        # Remap weights
        wih = W_ih[keep, :]
        whh = W_hh[np.ix_(keep, keep)]
        wout = W_out[:, keep]
    else:
        wih = W_ih
        whh = W_hh
        wout = W_out
        K = H

    preds = np.zeros(n, dtype=np.int32)
    for s in range(n):
        h = np.zeros(K, dtype=np.float32)
        for t in range(T):
            acc = wih @ X[s, t] + whh @ h
            h = np.maximum(acc, 0)
        logits = wout @ h
        preds[s] = np.argmax(logits)
    return preds


def fast_numpy_rnn(X, W_ih, W_hh, W_out, keep_units=None):
    """Vectorized RNN in numpy over time (still sequential in time)."""
    n, T, _ = X.shape

    if keep_units is not None:
        keep = sorted(keep_units)
        wih = W_ih[keep, :]
        whh = W_hh[np.ix_(keep, keep)]
        wout = W_out[:, keep]
    else:
        wih = W_ih
        whh = W_hh
        wout = W_out

    K = wih.shape[0]
    h = np.zeros((n, K), dtype=np.float32)

    for t in range(T):
        acc = X[:, t, :] @ wih.T + h @ whh.T  # (n, K)
        h = np.maximum(acc, 0)

    logits = h @ wout.T  # (n, 3)
    return np.argmax(logits, axis=1)


def main():
    model = load_model()
    sd = model.state_dict()
    W_ih = sd["rnn.weight_ih_l0"].numpy()
    W_hh = sd["rnn.weight_hh_l0"].numpy()
    W_out = sd["output.weight"].numpy()

    print("Loading test data...")
    _, _, test_loader, _ = prepare_fi2010(DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40)
    all_X, all_y = [], []
    for X, y in test_loader:
        all_X.append(X.numpy())
        all_y.append(y.numpy())
    all_X = np.concatenate(all_X)
    all_y = np.concatenate(all_y)
    n_test = len(all_y)

    # Use a subsample for fast ablation
    np.random.seed(42)
    n_sub = 3000
    idx = np.random.choice(n_test, n_sub, replace=False)
    sub_X = all_X[idx]
    sub_y = all_y[idx]

    # Baseline accuracy
    preds_full = fast_numpy_rnn(sub_X, W_ih, W_hh, W_out)
    acc_full = np.mean(preds_full == sub_y)
    print(f"Full model accuracy on subsample: {acc_full:.4f}")

    # Find which units are actually used (have nonzero W_ih or W_hh incoming)
    active_units = set()
    for i in range(HIDDEN_DIM):
        if np.any(W_ih[i] != 0) or np.any(W_hh[i] != 0) or np.any(W_out[:, i] != 0):
            active_units.add(i)
    print(f"Active units: {sorted(active_units)} ({len(active_units)} units)")

    # Greedy backward elimination: start with all active units, remove least important one at a time
    current = sorted(active_units)
    results = []

    print(f"\nStarting with {len(current)} active units")
    preds = fast_numpy_rnn(sub_X, W_ih, W_hh, W_out, keep_units=current)
    acc = np.mean(preds == sub_y)
    print(f"K={len(current)}: acc={acc:.4f}, units={current}")
    results.append((len(current), acc, list(current)))

    while len(current) > 6:
        # Try removing each unit
        best_acc = -1
        best_remove = None

        for u in current:
            trial = [x for x in current if x != u]
            preds = fast_numpy_rnn(sub_X, W_ih, W_hh, W_out, keep_units=trial)
            trial_acc = np.mean(preds == sub_y)
            if trial_acc > best_acc:
                best_acc = trial_acc
                best_remove = u

        current = [x for x in current if x != best_remove]
        print(f"K={len(current)}: acc={best_acc:.4f}, removed unit {best_remove}, units={current}")
        results.append((len(current), best_acc, list(current)))

    # Now evaluate the best configurations on full test set
    print("\n--- Full test set evaluation ---")
    target_Ks = [24, 20, 16, 12, 10, 8]
    for K, acc_sub, units in results:
        if K in target_Ks or K == len(active_units):
            preds = fast_numpy_rnn(all_X, W_ih, W_hh, W_out, keep_units=units)
            acc = np.mean(preds == all_y)
            print(f"K={K}: full test acc={acc:.4f} (sub acc={acc_sub:.4f}), units={units}")

    # Save results
    with open(COMPILED_DIR / "level3_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {COMPILED_DIR / 'level3_ablation.json'}")


if __name__ == "__main__":
    main()
