"""
Train small dense transformers to compare against the sparse transformer.

Sparse transformer: 85% sparse, ~2,050 active prunable params, 62.7% val, 61.6% test.
Non-prunable (pos_enc + layernorm): 3,264 params.
Total active: ~5,314 params.

We train dense transformers with similar TOTAL parameter counts by varying d_model and dim_ff.
"""
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from train_fi2010_transformer import MicroTransformer, evaluate
from data_fi2010 import prepare_fi2010

DATA_DIR = ROOT / "data" / "fi2010"
OUT_DIR = Path(__file__).resolve().parent


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_model(d_model, dim_ff, train_ld, val_ld, test_ld, epochs=200, lr=1e-3):
    model = MicroTransformer(
        n_features=40, d_model=d_model, nhead=1,
        dim_feedforward=dim_ff, seq_len=100, n_classes=3, bias=False,
    )
    n_params = count_params(model)
    print(f"  d_model={d_model}, dim_ff={dim_ff}, params={n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = 0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_ld:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            val = evaluate(model, val_ld, criterion, "cpu")
            if val["acc"] > best_val_acc:
                best_val_acc = val["acc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
            if epoch % 50 == 0:
                print(f"    E{epoch}: val={val['acc']:.2%} (best={best_val_acc:.2%} @E{best_epoch})")

    # Final eval with best model
    model.load_state_dict(best_state)
    val = evaluate(model, val_ld, criterion, "cpu")
    test = evaluate(model, test_ld, criterion, "cpu")
    return {
        "d_model": d_model,
        "dim_ff": dim_ff,
        "n_params": n_params,
        "val_acc": val["acc"],
        "test_acc": test["acc"],
        "best_epoch": best_epoch,
    }


if __name__ == "__main__":
    print("Loading data...")
    train_ld, val_ld, test_ld, info = prepare_fi2010(
        DATA_DIR, horizon=100, T=100, batch_size=256, n_features=40,
    )

    # Configurations: aim for a range around the sparse model's ~5,314 total active params
    # and ~2,050 active prunable params
    configs = [
        # Very small
        (4, 16),     # ~400 params
        (6, 24),     # ~900 params
        (8, 32),     # ~1,600 params
        (10, 40),    # ~2,500 params
        (12, 48),    # ~3,600 params
        (14, 56),    # ~4,900 params
        (16, 64),    # ~6,400 params
        (20, 80),    # ~10,000 params
        (24, 96),    # ~14,400 params
        # Reference: our full model
        (32, 128),   # ~16,928 params
    ]

    results = []
    for d_model, dim_ff in configs:
        print(f"\nTraining d_model={d_model}, dim_ff={dim_ff}...")
        r = train_model(d_model, dim_ff, train_ld, val_ld, test_ld, epochs=200)
        results.append(r)
        print(f"  -> val={r['val_acc']:.2%}, test={r['test_acc']:.2%}, params={r['n_params']:,}")

    # Add sparse model reference points
    results.append({
        "d_model": "32 (sparse 85%)",
        "dim_ff": "128 (sparse 85%)",
        "n_params": 5314,  # total active (prunable + non-prunable)
        "n_prunable_active": 2050,
        "val_acc": 0.627,
        "test_acc": 0.616,
        "best_epoch": "N/A (pruned)",
        "is_sparse": True,
    })

    # Save
    with open(OUT_DIR / "small_transformers_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*70}")
    print(f"{'Config':>20s} {'Params':>8s} {'Val':>8s} {'Test':>8s}")
    print(f"{'-'*70}")
    for r in results:
        label = f"d={r['d_model']},ff={r['dim_ff']}"
        sparse_tag = " *SPARSE*" if r.get("is_sparse") else ""
        print(f"{label:>20s} {r['n_params']:>8,} {r['val_acc']:>7.1%} {r['test_acc']:>7.1%}{sparse_tag}")
    print(f"{'='*70}")
    print("Done! Results saved to writeup/small_transformers_results.json")
