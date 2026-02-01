"""
Command-line interface for the sparse compiler.

Usage:
    python3 -m sparse_compiler compile --model model.pt --arch rnn --output compiled.c
    python3 -m sparse_compiler verify --model model.pt --compiled compiled.dylib --arch rnn
    python3 -m sparse_compiler pipeline --model model.pt --arch rnn --target-sparsity 0.9 --output out/
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def cmd_compile(args):
    """Compile a sparse model checkpoint to C code."""
    import torch
    from sparse_compiler.trace import trace_model
    from sparse_compiler.compile import compile_to_c

    model, state_dict = _load_model(args.model, args.arch, args)

    print(f"Tracing {args.arch} model...")
    traced = trace_model(model, args.arch, seq_len=args.seq_len)

    print(f"Compiling to C...")
    c_code = compile_to_c(traced, state_dict, output_path=args.output)

    print(f"Done. Output: {args.output}")


def cmd_verify(args):
    """Verify a compiled C library matches the PyTorch model."""
    import numpy as np
    import torch
    from sparse_compiler.verify import verify_compiled, compile_shared_library

    model, state_dict = _load_model(args.model, args.arch, args)

    # If given a .c file, compile it first
    compiled_path = Path(args.compiled)
    if compiled_path.suffix == ".c":
        compiled_path = compile_shared_library(str(compiled_path))

    # Load test data
    test_inputs, test_labels = _load_test_data(args)

    results = verify_compiled(
        model=model,
        lib_path=str(compiled_path),
        test_inputs=test_inputs,
        test_labels=test_labels,
        arch=args.arch,
        n_classes=args.n_classes,
    )


def cmd_pipeline(args):
    """Full pipeline: sparsify + compile + verify."""
    import torch
    import numpy as np
    from pathlib import Path

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load model
    model, state_dict = _load_model(args.model, args.arch, args)

    # Step 2: Sparsify (if not already sparse)
    if args.target_sparsity > 0:
        print(f"\n=== Sparsifying to {args.target_sparsity:.0%} sparsity ===")
        sys.path.insert(0, str(PROJECT_ROOT / "sparsify"))
        from sparsifier import MagnitudePruner

        # Simple one-shot magnitude pruning
        pruner = MagnitudePruner(
            model,
            target_sparsity=args.target_sparsity,
            prune_every=1,
            prune_count=999999,  # prune all at once
        )
        pruner.step()
        pruner.apply_masks()

        sparse_path = output_dir / "model_sparse.pt"
        torch.save(model.state_dict(), sparse_path)
        print(f"Sparse model saved: {sparse_path}")
        state_dict = model.state_dict()

    # Step 3: Compile
    print(f"\n=== Compiling to C ===")
    from sparse_compiler.trace import trace_model
    from sparse_compiler.compile import compile_to_c

    traced = trace_model(model, args.arch, seq_len=args.seq_len)
    c_path = output_dir / "model.c"
    compile_to_c(traced, state_dict, output_path=str(c_path))

    # Step 4: Build shared library
    from sparse_compiler.verify import compile_shared_library
    lib_path = compile_shared_library(str(c_path))

    # Step 5: Verify (if test data available)
    test_inputs, test_labels = _load_test_data(args)
    if test_inputs is not None:
        print(f"\n=== Verifying ===")
        from sparse_compiler.verify import verify_compiled
        verify_compiled(
            model=model,
            lib_path=str(lib_path),
            test_inputs=test_inputs,
            test_labels=test_labels,
            arch=args.arch,
            n_classes=args.n_classes,
        )

    print(f"\nPipeline complete. Output directory: {output_dir}")


def _load_model(model_path, arch, args):
    """Load a model from checkpoint based on architecture."""
    import torch

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

    if arch == "rnn":
        sys.path.insert(0, str(PROJECT_ROOT / "training"))
        from config import Config
        from train_fi2010 import MicroRNN_MC

        config = Config(
            hidden_dim=getattr(args, "hidden_dim", 32),
            n_layers=1,
            bias=False,
            features=[f"lob_{i}" for i in range(getattr(args, "n_features", 40))],
            seq_len=getattr(args, "seq_len", 100),
        )
        model = MicroRNN_MC(config, n_classes=getattr(args, "n_classes", 3))
        model.load_state_dict(state_dict)
        model.eval()
        return model, state_dict

    elif arch == "transformer":
        sys.path.insert(0, str(PROJECT_ROOT / "training"))
        from train_fi2010_transformer import MicroTransformer

        model = MicroTransformer(
            n_features=getattr(args, "n_features", 40),
            d_model=getattr(args, "d_model", 32),
            nhead=getattr(args, "nhead", 1),
            dim_feedforward=getattr(args, "dim_feedforward", 128),
            seq_len=getattr(args, "seq_len", 100),
            n_classes=getattr(args, "n_classes", 3),
            bias=False,
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model, state_dict

    elif arch == "gpt2":
        # HuggingFace GPT-2
        from transformers import GPT2LMHeadModel
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        model.eval()
        return model, model.state_dict()

    raise ValueError(f"Unknown arch: {arch}")


def _load_test_data(args):
    """Load test data for verification."""
    import numpy as np

    data_dir = getattr(args, "data", None)
    if data_dir is None:
        # Try default FI-2010 data
        default_data = PROJECT_ROOT / "data" / "fi2010"
        if default_data.exists():
            data_dir = str(default_data)
        else:
            return None, None

    try:
        sys.path.insert(0, str(PROJECT_ROOT / "training"))
        from data_fi2010 import prepare_fi2010

        _, _, test_loader, _ = prepare_fi2010(
            data_dir,
            horizon=getattr(args, "horizon", 100),
            T=getattr(args, "seq_len", 100),
            batch_size=256,
            n_features=getattr(args, "n_features", 40),
        )

        all_X, all_y = [], []
        for X, y in test_loader:
            all_X.append(X.numpy())
            all_y.append(y.numpy())
        return np.concatenate(all_X), np.concatenate(all_y)
    except Exception as e:
        print(f"Warning: could not load test data: {e}")
        return None, None


def main():
    parser = argparse.ArgumentParser(
        prog="sparse_compiler",
        description="Sparsify and compile neural networks to optimized C code",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ---- compile ----
    p_compile = subparsers.add_parser("compile", help="Compile sparse model to C")
    p_compile.add_argument("--model", required=True, help="Path to model checkpoint (.pt)")
    p_compile.add_argument("--arch", required=True, choices=["rnn", "transformer", "gpt2"])
    p_compile.add_argument("--output", required=True, help="Output C file path")
    p_compile.add_argument("--seq-len", type=int, default=100)
    p_compile.add_argument("--hidden-dim", type=int, default=32)
    p_compile.add_argument("--n-features", type=int, default=40)
    p_compile.add_argument("--n-classes", type=int, default=3)
    p_compile.add_argument("--d-model", type=int, default=32)
    p_compile.add_argument("--nhead", type=int, default=1)
    p_compile.add_argument("--dim-feedforward", type=int, default=128)

    # ---- verify ----
    p_verify = subparsers.add_parser("verify", help="Verify compiled model matches PyTorch")
    p_verify.add_argument("--model", required=True, help="PyTorch model checkpoint")
    p_verify.add_argument("--compiled", required=True, help="Compiled .c or .dylib/.so")
    p_verify.add_argument("--arch", required=True, choices=["rnn", "transformer", "gpt2"])
    p_verify.add_argument("--data", default=None, help="Path to test data directory")
    p_verify.add_argument("--seq-len", type=int, default=100)
    p_verify.add_argument("--hidden-dim", type=int, default=32)
    p_verify.add_argument("--n-features", type=int, default=40)
    p_verify.add_argument("--n-classes", type=int, default=3)
    p_verify.add_argument("--d-model", type=int, default=32)
    p_verify.add_argument("--nhead", type=int, default=1)
    p_verify.add_argument("--dim-feedforward", type=int, default=128)
    p_verify.add_argument("--horizon", type=int, default=100)

    # ---- pipeline ----
    p_pipe = subparsers.add_parser("pipeline", help="Full: sparsify + compile + verify")
    p_pipe.add_argument("--model", required=True)
    p_pipe.add_argument("--arch", required=True, choices=["rnn", "transformer", "gpt2"])
    p_pipe.add_argument("--output", required=True, help="Output directory")
    p_pipe.add_argument("--target-sparsity", type=float, default=0.9)
    p_pipe.add_argument("--data", default=None)
    p_pipe.add_argument("--seq-len", type=int, default=100)
    p_pipe.add_argument("--hidden-dim", type=int, default=32)
    p_pipe.add_argument("--n-features", type=int, default=40)
    p_pipe.add_argument("--n-classes", type=int, default=3)
    p_pipe.add_argument("--d-model", type=int, default=32)
    p_pipe.add_argument("--nhead", type=int, default=1)
    p_pipe.add_argument("--dim-feedforward", type=int, default=128)
    p_pipe.add_argument("--horizon", type=int, default=100)

    args = parser.parse_args()

    if args.command == "compile":
        cmd_compile(args)
    elif args.command == "verify":
        cmd_verify(args)
    elif args.command == "pipeline":
        cmd_pipeline(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
