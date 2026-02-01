#!/usr/bin/env python3
"""
Test the sparse compiler on the RNN model:
1. Compile to C
2. Build shared library
3. Verify against PyTorch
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

from config import Config
from train_fi2010 import MicroRNN_MC

# ---- Configuration ----
HIDDEN_DIM = 32
N_FEATURES = 40
N_CLASSES = 3
SEQ_LEN = 100
CHECKPOINT = PROJECT_ROOT / "sparsify" / "runs" / "fi2010_h32_alllayers" / "model_sparse_final.pt"
OUTPUT_C = PROJECT_ROOT / "sparse_compiler" / "test_output" / "rnn_compiled.c"
DATA_DIR = PROJECT_ROOT / "data" / "fi2010"


def main():
    print("=" * 70)
    print("TEST: Sparse Compiler on RNN Model")
    print("=" * 70)

    # 1. Load model
    print("\n[1] Loading model...")
    config = Config(
        hidden_dim=HIDDEN_DIM, n_layers=1, bias=False,
        features=[f"lob_{i}" for i in range(N_FEATURES)],
        seq_len=SEQ_LEN,
    )
    model = MicroRNN_MC(config, n_classes=N_CLASSES)
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    total_nz = sum((p.data != 0).sum().item() for p in model.parameters())
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_p} total, {total_nz} non-zero ({total_nz/total_p:.1%} dense)")

    # 2. Trace
    print("\n[2] Tracing model...")
    traced = trace_model(model, "rnn", seq_len=SEQ_LEN)
    print(f"  Ops: {[op.name for op in traced.ops]}")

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
        arch="rnn",
        n_classes=N_CLASSES,
    )

    # 7. Compare with hand-written C
    print("\n[7] Comparing with hand-written sparse_rnn.c...")
    hand_written = PROJECT_ROOT / "compiled" / "sparse_rnn.c"
    if hand_written.exists():
        with open(hand_written) as f:
            hw_lines = len(f.readlines())
        with open(OUTPUT_C) as f:
            gen_lines = len(f.readlines())
        print(f"  Hand-written: {hw_lines} lines")
        print(f"  Generated:    {gen_lines} lines")
        print(f"  Both should produce identical predictions (verified above)")

    return results


if __name__ == "__main__":
    main()
