"""
Two-stage benchmark: Symbolic model (fast path) + Sparse Transformer (slow path).

If symbolic model is confident (margin > threshold), use it.
Otherwise, fall through to the sparse transformer.
"""
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from train_fi2010_transformer import MicroTransformer, evaluate
from data_fi2010 import prepare_fi2010

DATA_DIR = ROOT / "data" / "fi2010"
TRANS_CKPT = ROOT / "sparsify" / "transformer_pruning" / "checkpoint_pruned.pt"


def load_transformer():
    model = MicroTransformer(
        n_features=40, d_model=32, nhead=1,
        dim_feedforward=128, seq_len=100, n_classes=3, bias=False,
    )
    model.load_state_dict(torch.load(TRANS_CKPT, weights_only=True))
    model.eval()
    return model


def symbolic_model(X, params):
    """
    Tuned symbolic v3: 7 EMAs -> 10 features -> logistic regression.
    X: (batch, 100, 40) numpy array
    Returns: logits (batch, 3), computed per-sample
    """
    d_fast, d_med, d_slow, d_price, d_deep, d_mom, d_cd = (
        params["d_fast"], params["d_med"], params["d_slow"],
        params["d_price"], params["d_deep"], params["d_mom"], params["d_cd"]
    )
    ow = np.array(params["output_weights"])  # (10, 3)
    mu = np.array(params["mu"])
    sigma = np.array(params["sigma"])

    batch_size, seq_len, n_feat = X.shape
    all_logits = np.zeros((batch_size, 3))

    for b in range(batch_size):
        # EMAs
        ema_fast = 0.0
        ema_med = 0.0
        ema_slow = 0.0
        ema_price = 0.0
        ema_deep = 0.0
        ema_mom = 0.0
        ema_cd = 0.0
        prev_imb = 0.0

        for t in range(seq_len):
            x = X[b, t]
            # Volume imbalance at best quotes
            ask_vol = x[1]
            bid_vol = x[3]
            denom = ask_vol + bid_vol
            imb = (bid_vol - ask_vol) / denom if abs(denom) > 1e-8 else 0.0

            # Deep book imbalance (levels 5-9)
            deep_bid = sum(x[4*i + 3] for i in range(5, 10))
            deep_ask = sum(x[4*i + 1] for i in range(5, 10))
            deep_denom = deep_bid + deep_ask
            deep_imb = (deep_bid - deep_ask) / deep_denom if abs(deep_denom) > 1e-8 else 0.0

            # Mid price
            mid = (x[0] + x[2]) / 2.0

            # Change detection
            cd_input = abs(imb - prev_imb)
            prev_imb = imb

            # Update EMAs
            ema_fast = d_fast * ema_fast + (1 - d_fast) * imb
            ema_med = d_med * ema_med + (1 - d_med) * imb
            ema_slow = d_slow * ema_slow + (1 - d_slow) * imb
            ema_price = d_price * ema_price + (1 - d_price) * mid
            ema_deep = d_deep * ema_deep + (1 - d_deep) * deep_imb
            ema_mom = d_mom * ema_mom + (1 - d_mom) * (mid - ema_price)
            ema_cd = d_cd * ema_cd + (1 - d_cd) * cd_input

        # Build 10 features
        features = np.array([
            ema_fast, ema_med, ema_slow, ema_price, ema_deep, ema_mom, ema_cd,
            ema_fast - ema_slow,   # imbalance trend
            ema_fast * ema_fast,   # imbalance squared
            1.0,                   # bias
        ])

        # Standardize
        features = (features - mu) / sigma

        # Logistic regression
        all_logits[b] = features @ ow

    return all_logits


def load_symbolic_params():
    """Load the tuned symbolic v3 params from the hybrid agent."""
    # Try loading from all_results_v3.json
    results_path = ROOT / "compiled" / "agent_hybrid" / "all_results_v3.json"
    if results_path.exists():
        results = json.load(open(results_path))
        # Find sym_v3 entry
        for r in results:
            if "sym_v3" in r.get("name", "").lower() or "tuned" in r.get("name", "").lower():
                if "params" in r:
                    return r["params"]

    # Fallback: use the params from the hybrid agent summary
    # These are the tuned symbolic v3 parameters
    return {
        "d_fast": 0.72, "d_med": 0.86, "d_slow": 0.935,
        "d_price": 0.955, "d_deep": 0.89, "d_mom": 0.915, "d_cd": 0.83,
        "output_weights": None,  # need to fit
        "mu": None,
        "sigma": None,
    }


def fit_symbolic(train_X, train_y, params):
    """Fit the logistic regression head for the symbolic model."""
    from sklearn.linear_model import LogisticRegression

    batch_size, seq_len, n_feat = train_X.shape
    d_fast, d_med, d_slow = params["d_fast"], params["d_med"], params["d_slow"]
    d_price, d_deep, d_mom, d_cd = params["d_price"], params["d_deep"], params["d_mom"], params["d_cd"]

    features_all = []
    for b in range(batch_size):
        ema_fast = ema_med = ema_slow = ema_price = ema_deep = ema_mom = ema_cd = 0.0
        prev_imb = 0.0
        for t in range(seq_len):
            x = train_X[b, t]
            ask_vol, bid_vol = x[1], x[3]
            denom = ask_vol + bid_vol
            imb = (bid_vol - ask_vol) / denom if abs(denom) > 1e-8 else 0.0

            deep_bid = sum(x[4*i + 3] for i in range(5, 10))
            deep_ask = sum(x[4*i + 1] for i in range(5, 10))
            deep_denom = deep_bid + deep_ask
            deep_imb = (deep_bid - deep_ask) / deep_denom if abs(deep_denom) > 1e-8 else 0.0

            mid = (x[0] + x[2]) / 2.0
            cd_input = abs(imb - prev_imb)
            prev_imb = imb

            ema_fast = d_fast * ema_fast + (1 - d_fast) * imb
            ema_med = d_med * ema_med + (1 - d_med) * imb
            ema_slow = d_slow * ema_slow + (1 - d_slow) * imb
            ema_price = d_price * ema_price + (1 - d_price) * mid
            ema_deep = d_deep * ema_deep + (1 - d_deep) * deep_imb
            ema_mom = d_mom * ema_mom + (1 - d_mom) * (mid - ema_price)
            ema_cd = d_cd * ema_cd + (1 - d_cd) * cd_input

        features_all.append([
            ema_fast, ema_med, ema_slow, ema_price, ema_deep, ema_mom, ema_cd,
            ema_fast - ema_slow, ema_fast * ema_fast, 1.0,
        ])

    features_all = np.array(features_all)
    mu = features_all.mean(axis=0)
    sigma = features_all.std(axis=0)
    sigma[sigma < 1e-8] = 1.0
    features_all = (features_all - mu) / sigma

    clf = LogisticRegression(C=5.0, max_iter=1000, multi_class='multinomial')
    clf.fit(features_all, train_y)

    # Output weights: (10, 3) = coef_.T + intercept as bias feature
    ow = clf.coef_.T  # (10, 3)

    params["output_weights"] = ow.tolist()
    params["mu"] = mu.tolist()
    params["sigma"] = sigma.tolist()
    return params


def twostage_predict(X_np, sym_params, transformer, thresholds):
    """
    Two-stage: symbolic first, transformer fallback.
    Returns dict of threshold -> (preds, fast_frac, avg_time_estimate)
    """
    batch_size = X_np.shape[0]

    # Run symbolic on everything
    sym_logits = symbolic_model(X_np, sym_params)
    sym_preds = sym_logits.argmax(axis=1)

    # Confidence = margin between top-2 logits
    sorted_logits = np.sort(sym_logits, axis=1)
    margins = sorted_logits[:, -1] - sorted_logits[:, -2]

    # Run transformer on everything (we'll select per-threshold)
    X_torch = torch.from_numpy(X_np).float()
    with torch.no_grad():
        trans_logits = transformer(X_torch).numpy()
    trans_preds = trans_logits.argmax(axis=1)

    results = {}
    for t in thresholds:
        confident = margins >= t
        fast_frac = confident.mean()

        # Use symbolic where confident, transformer where not
        preds = np.where(confident, sym_preds, trans_preds)
        results[t] = {
            "preds": preds,
            "fast_frac": fast_frac,
        }

    return results


if __name__ == "__main__":
    print("Loading data...")
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )

    # Collect all data as numpy
    print("Collecting data arrays...")
    def collect(loader):
        Xs, ys = [], []
        for X, y in loader:
            Xs.append(X.numpy())
            ys.append(y.numpy())
        return np.concatenate(Xs), np.concatenate(ys)

    # Use a subset for fitting symbolic (first 10K train samples)
    train_X_all, train_y_all = collect(train_ld)
    val_X, val_y = collect(val_ld)
    test_X, test_y = collect(test_ld)

    n_fit = min(10000, len(train_X_all))
    print(f"Fitting symbolic model on {n_fit} training samples...")
    sym_params = {
        "d_fast": 0.72, "d_med": 0.86, "d_slow": 0.935,
        "d_price": 0.955, "d_deep": 0.89, "d_mom": 0.915, "d_cd": 0.83,
    }
    sym_params = fit_symbolic(train_X_all[:n_fit], train_y_all[:n_fit], sym_params)

    # Symbolic baseline on test
    print("\nSymbolic model on test set...")
    sym_logits = symbolic_model(test_X, sym_params)
    sym_acc = (sym_logits.argmax(axis=1) == test_y).mean()
    print(f"  Symbolic test acc: {sym_acc:.2%}")

    # Transformer baseline
    print("\nLoading transformer...")
    transformer = load_transformer()
    with torch.no_grad():
        trans_logits = transformer(torch.from_numpy(test_X).float()).numpy()
    trans_acc = (trans_logits.argmax(axis=1) == test_y).mean()
    print(f"  Transformer test acc: {trans_acc:.2%}")

    # Two-stage at various thresholds
    thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    print(f"\nTwo-stage results (sym + transformer):")
    print(f"{'Threshold':>10s} {'Accuracy':>10s} {'Fast%':>8s} {'Est us/samp':>12s}")
    print("-" * 45)

    SYM_US = 0.30    # symbolic latency from hybrid agent benchmarks
    TRANS_US = 1.75   # transformer W=20 latency

    all_results = []
    for t in thresholds:
        sorted_logits = np.sort(sym_logits, axis=1)
        margins = sorted_logits[:, -1] - sorted_logits[:, -2]
        confident = margins >= t

        fast_frac = confident.mean()
        sym_preds = sym_logits.argmax(axis=1)
        trans_preds = trans_logits.argmax(axis=1)
        preds = np.where(confident, sym_preds, trans_preds)
        acc = (preds == test_y).mean()

        est_us = fast_frac * SYM_US + (1 - fast_frac) * (SYM_US + TRANS_US)

        print(f"{t:10.2f} {acc:10.2%} {fast_frac:7.1%} {est_us:11.2f}")
        all_results.append({
            "threshold": t,
            "accuracy": round(float(acc), 4),
            "fast_fraction": round(float(fast_frac), 4),
            "estimated_us": round(float(est_us), 3),
            "sym_us": SYM_US,
            "trans_us": TRANS_US,
        })

    # Also try with exact transformer (W=100, 7.43 us)
    print(f"\n--- With exact transformer (W=100, 7.43 us) ---")
    TRANS_EXACT_US = 7.43
    print(f"{'Threshold':>10s} {'Accuracy':>10s} {'Fast%':>8s} {'Est us/samp':>12s}")
    print("-" * 45)
    for t in thresholds:
        sorted_logits = np.sort(sym_logits, axis=1)
        margins = sorted_logits[:, -1] - sorted_logits[:, -2]
        confident = margins >= t
        fast_frac = confident.mean()
        sym_preds = sym_logits.argmax(axis=1)
        trans_preds = trans_logits.argmax(axis=1)
        preds = np.where(confident, sym_preds, trans_preds)
        acc = (preds == test_y).mean()
        est_us = fast_frac * SYM_US + (1 - fast_frac) * (SYM_US + TRANS_EXACT_US)
        print(f"{t:10.2f} {acc:10.2%} {fast_frac:7.1%} {est_us:11.2f}")

    # Save
    out = {
        "symbolic_acc": round(float(sym_acc), 4),
        "transformer_acc": round(float(trans_acc), 4),
        "twostage_results": all_results,
    }
    out_path = ROOT / "compiled" / "twostage_transformer_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path}")
