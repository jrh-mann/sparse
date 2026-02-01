"""
sparse_compiler — Sparsify and compile neural networks to optimized C code.

Supported architectures: RNN, Transformer (1-layer), GPT-2.
"""

from sparse_compiler.trace import trace_model, Op
from sparse_compiler.compile import compile_to_c
from sparse_compiler.verify import verify_compiled

__all__ = ["trace_model", "compile_to_c", "verify_compiled", "Op"]
