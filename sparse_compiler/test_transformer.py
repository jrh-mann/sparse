#!/usr/bin/env python3
"""
Test the sparse compiler on the Transformer model.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "training"))

import torch
import numpy as np

from sparse_compiler.trace import trace_model
from sparse_compiler.compile import compile_to_c
from sparse_compiler.verify import compile_shared_library, verify_compiled

from train_fi2010_transformer import MicroTransformer

# ---- Configuration ----
N_FEATURES = 40
D_MODEL = 32
NHEAD = 1
DIM_FF = 128
SEQ_LEN = 100
N_CLASSES = 3
CHECKPOINT = PROJECT_ROOT / "training" / "runs_fi2010_transformer" / "d32_k100_T100" / "model_best.pt"
OUTPUT_C = PROJECT_ROOT / "sparse_compiler" / "test_output" / "transformer_compiled.c"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"


def main():
    print("=" * 70)
    print("TEST: Sparse Compiler on Transformer Model")
    print("=" * 70)

    if not CHECKPOINT.exists():
        print(f"Checkpoint not found: {CHECKPOINT}")
        print("Transformer training may not be complete yet.")
        return

    # 1. Load model
    print("\n[1] Loading model...")
    model = MicroTransformer(
        n_features=N_FEATURES, d_model=D_MODEL, nhead=NHEAD,
        dim_feedforward=DIM_FF, seq_len=SEQ_LEN, n_classes=N_CLASSES, bias=False,
    )
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    total_nz = sum((p.data != 0).sum().item() for p in model.parameters())
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_p} total, {total_nz} non-zero ({total_nz/total_p:.1%} dense)")

    # Print parameter names for debugging
    for name, p in model.named_parameters():
        nz = (p.data != 0).sum().item()
        print(f"  {name}: {list(p.shape)} -> {nz}/{p.numel()} non-zero")

    # 2. Trace
    print("\n[2] Tracing model...")
    traced = trace_model(model, "transformer", seq_len=SEQ_LEN)
    print(f"  Ops ({len(traced.ops)}):")
    for op in traced.ops:
        print(f"    {op.op_type}: {op.name} (weights: {op.weight_names})")

    # 3. Compile to C
    print("\n[3] Compiling to C...")
    OUTPUT_C.parent.mkdir(parents=True, exist_ok=True)
    c_code = compile_to_c(traced, sd, output_path=str(OUTPUT_C))

    # 4. Build shared library
    print("\n[4] Building shared library...")
    lib_path = compile_shared_library(str(OUTPUT_C))

    # 5. Load test data
    print("\n[5] Loading test data...")
    try:
        from data_fi2010 import prepare_fi2010
        _, _, test_loader, _ = prepare_fi2010(
            DATA_DIR, horizon=100, T=SEQ_LEN, batch_size=256, n_features=N_FEATURES,
        )
        all_X, all_y = [], []
        for X, y in test_loader:
            all_X.append(X.numpy())
            all_y.append(y.numpy())
        test_inputs = np.concatenate(all_X)
        test_labels = np.concatenate(all_y)
        print(f"  Test samples: {len(test_labels)}")
    except Exception as e:
        print(f"  Could not load FI-2010 data: {e}")
        print("  Using random test data instead...")
        test_inputs = np.random.randn(100, SEQ_LEN, N_FEATURES).astype(np.float32)
        test_labels = None

    # 6. Verify
    print("\n[6] Running verification...")
    results = verify_compiled(
        model=model,
        lib_path=str(lib_path),
        test_inputs=test_inputs,
        test_labels=test_labels,
        arch="transformer",
        n_classes=N_CLASSES,
    )

    return results


if __name__ == "__main__":
    main()
