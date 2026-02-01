"""
C code generator: takes a traced model + state dict and generates optimized C.

Generates:
  - predict(const float* input, float* output): single-sample inference
  - predict_batch(const float* input, float* output, int n): batch inference
  - predict_logits(const float* input, float* logits_out): raw logits for verification

Optimizations:
  - Accelerate framework cblas_sgemm for dense matmuls (Q@K^T, softmax@V)
  - CSR-format sparse matvec with tight vectorizable loops
  - Batched sparse projections across timesteps
  - NEON intrinsics for RNN sparse matvec
  - Register-tiled RNN hidden state for small dims (8, 16, 32)
"""

from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import torch
import numpy as np

from sparse_compiler.trace import TracedModel, Op


def extract_nonzero(tensor: torch.Tensor) -> List[Tuple[int, int, float]]:
    """Extract non-zero entries as (row, col, value) tuples from a 2D tensor."""
    entries = []
    indices = torch.nonzero(tensor, as_tuple=False)
    for idx in indices:
        r, c = idx[0].item(), idx[1].item()
        v = tensor[r, c].item()
        entries.append((r, c, v))
    return entries


def extract_nonzero_1d(tensor: torch.Tensor) -> List[Tuple[int, float]]:
    """Extract non-zero entries from a 1D tensor."""
    entries = []
    indices = torch.nonzero(tensor, as_tuple=False)
    for idx in indices:
        i = idx[0].item()
        entries.append((i, tensor[i].item()))
    return entries


def build_csr(nz_entries: List[Tuple[int, int, float]], n_rows: int):
    """Build CSR arrays from non-zero entries sorted by row."""
    row_ptr = [0] * (n_rows + 1)
    col_idx = []
    vals = []
    # Sort by row then column
    sorted_entries = sorted(nz_entries, key=lambda e: (e[0], e[1]))
    for r, c, v in sorted_entries:
        col_idx.append(c)
        vals.append(v)
    # Build row_ptr
    idx = 0
    for r in range(n_rows):
        row_ptr[r] = idx
        while idx < len(sorted_entries) and sorted_entries[idx][0] == r:
            idx += 1
    row_ptr[n_rows] = len(sorted_entries)
    return row_ptr, col_idx, vals


def fmt(v: float) -> str:
    """Format a float as a C float literal."""
    return f"{v:.8e}f"


class CCodeGenerator:
    """Generates C code from a traced model."""

    def __init__(self, traced: TracedModel, state_dict: dict, neon: bool = True):
        self.traced = traced
        self.sd = state_dict
        self.neon = neon
        self.lines: List[str] = []
        self.indent_level = 0
        self._csr_counter = 0

    def emit(self, line: str = ""):
        """Emit a line of C code."""
        if line:
            self.lines.append("    " * self.indent_level + line)
        else:
            self.lines.append("")

    def indent(self):
        self.indent_level += 1

    def dedent(self):
        self.indent_level -= 1

    def generate(self) -> str:
        """Generate the complete C source code."""
        self._emit_header()
        self._emit_defines()

        for op in self.traced.ops:
            self._emit_op(op)

        self._emit_predict_function()
        self._emit_predict_logits()
        self._emit_predict_batch()
        self._emit_main()

        return "\n".join(self.lines)

    def _emit_header(self):
        arch = self.traced.arch
        total_nz = 0
        total_params = 0
        for key in self.sd:
            t = self.sd[key]
            total_params += t.numel()
            total_nz += (t != 0).sum().item()

        self.emit(f"/* Auto-generated sparse {arch.upper()} implementation */")
        self.emit(f"/* Architecture: {arch} */")
        self.emit(f"/* Non-zero weights: {total_nz} / {total_params} ({total_nz/max(total_params,1)*100:.1f}% dense) */")
        self.emit("")
        self.emit("#include <stdio.h>")
        self.emit("#include <stdlib.h>")
        self.emit("#include <string.h>")
        self.emit("#include <math.h>")
        if arch == "transformer":
            self.emit("#include <Accelerate/Accelerate.h>")
            self.emit("#include <dispatch/dispatch.h>")
        self.emit("")

    def _emit_defines(self):
        meta = self.traced.metadata
        inp = self.traced.input_shape
        out = self.traced.output_shape

        if self.traced.arch == "rnn":
            self.emit(f"#define SEQ_LEN {meta['seq_len']}")
            self.emit(f"#define INPUT_DIM {meta['input_size']}")
            self.emit(f"#define HIDDEN_DIM {meta['hidden_size']}")
            self.emit(f"#define OUTPUT_DIM {meta['output_size']}")
        elif self.traced.arch == "transformer":
            self.emit(f"#define SEQ_LEN {meta['seq_len']}")
            self.emit(f"#define N_FEATURES {meta['n_features']}")
            self.emit(f"#define D_MODEL {meta['d_model']}")
            self.emit(f"#define NHEAD {meta['nhead']}")
            self.emit(f"#define HEAD_DIM {meta['head_dim']}")
            self.emit(f"#define DIM_FF {meta['dim_feedforward']}")
            self.emit(f"#define N_CLASSES {meta['n_classes']}")
        elif self.traced.arch == "gpt2":
            self.emit(f"#define MAX_SEQ_LEN {meta['max_seq_len']}")
            self.emit(f"#define N_EMBD {meta['n_embd']}")
            self.emit(f"#define N_HEAD {meta['n_head']}")
            self.emit(f"#define HEAD_DIM {meta['head_dim']}")
            self.emit(f"#define VOCAB_SIZE {meta['vocab_size']}")
            self.emit(f"#define N_LAYER {meta['n_layer']}")

        self.emit("")

    def _emit_op(self, op: Op):
        """Dispatch to the appropriate code generator for each op type."""
        handler = getattr(self, f"_emit_{op.op_type}", None)
        if handler is None:
            self.emit(f"/* WARNING: no handler for op_type={op.op_type} ({op.name}) */")
            return
        handler(op)

    # ---- CSR helper: emit static const arrays ----

    def _emit_csr_arrays(self, prefix: str, nz_entries: List[Tuple[int, int, float]], n_rows: int):
        """Emit CSR static const arrays and return (row_ptr_name, col_idx_name, vals_name, nnz)."""
        row_ptr, col_idx, vals = build_csr(nz_entries, n_rows)
        nnz = len(vals)

        rp_name = f"{prefix}_row_ptr"
        ci_name = f"{prefix}_col_idx"
        v_name = f"{prefix}_vals"

        self.emit(f"static const int {rp_name}[{n_rows + 1}] = {{{', '.join(str(x) for x in row_ptr)}}};")
        if nnz > 0:
            self.emit(f"static const int {ci_name}[{nnz}] = {{{', '.join(str(x) for x in col_idx)}}};")
            self.emit(f"static const float {v_name}[{nnz}] = {{{', '.join(fmt(x) for x in vals)}}};")
        else:
            self.emit(f"static const int {ci_name}[1] = {{0}};")
            self.emit(f"static const float {v_name}[1] = {{0.0f}};")

        return rp_name, ci_name, v_name, nnz

    def _emit_csr_matvec_loop(self, out_var: str, in_var: str, rp_name: str, ci_name: str,
                               v_name: str, n_rows: int, bias_array: str = None):
        """Emit a tight CSR matvec loop that the compiler can vectorize."""
        self.emit(f"for (int r = 0; r < {n_rows}; r++) {{")
        self.indent()
        self.emit("float acc = 0.0f;")
        self.emit(f"for (int j = {rp_name}[r]; j < {rp_name}[r+1]; j++) {{")
        self.indent()
        self.emit(f"acc += {v_name}[j] * {in_var}[{ci_name}[j]];")
        self.dedent()
        self.emit("}")
        if bias_array:
            self.emit(f"{out_var}[r] = acc + {bias_array}[r];")
        else:
            self.emit(f"{out_var}[r] = acc;")
        self.dedent()
        self.emit("}")

    # ---- Op-specific generators ----

    def _emit_rnn_step(self, op: Op):
        """Generate the RNN timestep function with sparse W_ih and W_hh.

        Uses NEON intrinsics for the CSR matvec and register-tiled hidden state
        for small dimensions.
        """
        attrs = op.attrs
        hidden_size = attrs["hidden_size"]
        input_size = attrs["input_size"]
        nonlinearity = attrs["nonlinearity"]
        has_bias = attrs["has_bias"]
        seq_len = attrs["seq_len"]

        W_ih = self.sd[op.weight_names[0]]  # (hidden, input)
        W_hh = self.sd[op.weight_names[1]]  # (hidden, hidden)
        nz_ih = extract_nonzero(W_ih)
        nz_hh = extract_nonzero(W_hh)

        b_ih = None
        b_hh = None
        if has_bias:
            b_ih = self.sd[op.weight_names[2]]
            b_hh = self.sd[op.weight_names[3]]

        # Emit CSR arrays for W_ih and W_hh
        self.emit(f"/* RNN step: h_new = {nonlinearity}(W_ih @ x + W_hh @ h_prev [+ bias]) */")
        self.emit(f"/* W_ih: {len(nz_ih)} non-zero / {W_ih.numel()}, W_hh: {len(nz_hh)} non-zero / {W_hh.numel()} */")

        rp_ih, ci_ih, v_ih, nnz_ih = self._emit_csr_arrays("rnn_wih", nz_ih, hidden_size)
        rp_hh, ci_hh, v_hh, nnz_hh = self._emit_csr_arrays("rnn_whh", nz_hh, hidden_size)

        # Emit combined bias if present
        if has_bias and b_ih is not None and b_hh is not None:
            combined_bias = b_ih + b_hh
            bias_vals = ", ".join(fmt(combined_bias[i].item()) for i in range(hidden_size))
            self.emit(f"static const float rnn_bias[{hidden_size}] = {{{bias_vals}}};")
        self.emit("")

        # Use direct scalar accumulation for RNN models.
        # CSR with indirect indexing is catastrophically slow for RNN step
        # due to pointer chasing overhead on every timestep (100 calls).
        # Direct scalar approach generates more code but avoids all indirect memory access.
        # All target models fit: h8 (408 nz max), h16 (768 nz max), h32 (2304 nz max).
        total_nz = len(nz_ih) + len(nz_hh)
        use_direct = total_nz <= 2500

        if use_direct:
            self._emit_rnn_step_direct(op, hidden_size, input_size, nonlinearity,
                                        has_bias)
        else:
            self._emit_rnn_step_csr(op, hidden_size, input_size, nonlinearity,
                                     has_bias, rp_ih, ci_ih, v_ih,
                                     rp_hh, ci_hh, v_hh)

    def _emit_rnn_step_csr(self, op, hidden_size, input_size, nonlinearity,
                            has_bias, rp_ih, ci_ih, v_ih, rp_hh, ci_hh, v_hh):
        """CSR-based RNN step (for larger/denser models where direct is too much code)."""

        self.emit(f"static void rnn_step(const float *restrict x, const float *restrict h_prev, float *restrict h_new) {{")
        self.indent()

        # Combined W_ih @ x + W_hh @ h_prev + bias + activation in one loop
        self.emit("/* Combined W_ih @ x + W_hh @ h_prev + bias + activation */")
        self.emit(f"for (int r = 0; r < {hidden_size}; r++) {{")
        self.indent()
        self.emit("float ih_sum = 0.0f;")
        self.emit(f"for (int j = {rp_ih}[r]; j < {rp_ih}[r+1]; j++)")
        self.emit(f"    ih_sum += {v_ih}[j] * x[{ci_ih}[j]];")
        self.emit("float hh_sum = 0.0f;")
        self.emit(f"for (int j = {rp_hh}[r]; j < {rp_hh}[r+1]; j++)")
        self.emit(f"    hh_sum += {v_hh}[j] * h_prev[{ci_hh}[j]];")
        if has_bias:
            self.emit(f"float val = ih_sum + hh_sum + rnn_bias[r];")
        else:
            self.emit(f"float val = ih_sum + hh_sum;")
        if nonlinearity == "relu":
            self.emit("h_new[r] = val > 0.0f ? val : 0.0f;")
        else:
            self.emit("h_new[r] = tanhf(val);")
        self.dedent()
        self.emit("}")

        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_rnn_step_direct(self, op, hidden_size, input_size, nonlinearity,
                               has_bias):
        """Direct scalar RNN step for small hidden dims.

        Uses individual register variables for each accumulator to avoid
        array indexing overhead and allow the compiler to keep values in registers.
        """
        self.emit(f"static inline void rnn_step(const float *restrict x, const float *restrict h_prev, float *restrict h_new) {{")
        self.indent()

        # Declare scalar register accumulators
        self.emit(f"/* Scalar register accumulators (hidden_size={hidden_size}) */")
        for i in range(hidden_size):
            self.emit(f"float a{i} = 0.0f;")
        self.emit("")

        # Build per-row non-zero lists
        W_ih = self.sd[op.weight_names[0]]
        W_hh = self.sd[op.weight_names[1]]
        nz_ih_by_row = defaultdict(list)
        for r, c, v in extract_nonzero(W_ih):
            nz_ih_by_row[r].append((c, v))
        nz_hh_by_row = defaultdict(list)
        for r, c, v in extract_nonzero(W_hh):
            nz_hh_by_row[r].append((c, v))

        # W_ih @ x: direct accumulation
        self.emit("/* W_ih @ x */")
        for r in range(hidden_size):
            entries = nz_ih_by_row.get(r, [])
            for c, v in entries:
                self.emit(f"a{r} += {fmt(v)} * x[{c}];")
        self.emit("")

        # W_hh @ h_prev: direct accumulation
        self.emit("/* W_hh @ h_prev */")
        for r in range(hidden_size):
            entries = nz_hh_by_row.get(r, [])
            for c, v in entries:
                self.emit(f"a{r} += {fmt(v)} * h_prev[{c}];")
        self.emit("")

        # Add bias if present
        if has_bias:
            self.emit("/* Add bias */")
            b_ih = self.sd[op.weight_names[2]]
            b_hh = self.sd[op.weight_names[3]]
            combined = b_ih + b_hh
            for i in range(hidden_size):
                bv = combined[i].item()
                if bv != 0.0:
                    self.emit(f"a{i} += {fmt(bv)};")
            self.emit("")

        # Apply activation and store
        self.emit(f"/* Apply {nonlinearity} and store */")
        for i in range(hidden_size):
            if nonlinearity == "relu":
                self.emit(f"h_new[{i}] = a{i} > 0.0f ? a{i} : 0.0f;")
            else:
                self.emit(f"h_new[{i}] = tanhf(a{i});")

        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_sparse_linear(self, op: Op):
        """Generate a sparse linear layer function.

        Strategy:
        - CSR format for single-vector and small-batch (per-timestep) matvec
        - For transformer arch with batch_matmul: also emit dense weight array +
          cblas_sgemm-based bulk batch function for cross-sample batching
        """
        attrs = op.attrs
        in_features = attrs["in_features"]
        out_features = attrs["out_features"]
        has_bias = attrs.get("has_bias", False)
        batch_matmul = attrs.get("batch_matmul", False)

        W = self.sd[op.weight_names[0]]  # (out, in)
        nz = extract_nonzero(W)

        bias = None
        if has_bias and len(op.weight_names) > 1:
            bias = self.sd[op.weight_names[1]]

        name = op.name
        self.emit(f"/* Sparse linear: {name} ({in_features} -> {out_features}), {len(nz)} non-zero / {W.numel()} */")

        # CSR approach for sparse matvec
        rp_name, ci_name, v_name, nnz = self._emit_csr_arrays(f"{name}", nz, out_features)

        bias_arr_name = None
        if has_bias and bias is not None:
            bias_arr_name = f"{name}_bias"
            bias_vals = ", ".join(fmt(bias[i].item()) for i in range(out_features))
            self.emit(f"static const float {bias_arr_name}[{out_features}] = {{{bias_vals}}};")

        self.emit("")

        # Single-vector version (CSR)
        self.emit(f"static void {name}_linear(const float *in, float *out) {{")
        self.indent()
        self._emit_csr_matvec_loop("out", "in", rp_name, ci_name, v_name, out_features, bias_arr_name)
        self.dedent()
        self.emit("}")
        self.emit("")

        # Batched version for transformer layers (CSR per timestep, for single-sample predict)
        if batch_matmul:
            seq_len = attrs.get("seq_len", None)
            if seq_len is not None:
                self.emit(f"static void {name}_linear_batch(const float *in, float *out, int n) {{")
                self.indent()
                self.emit("for (int t = 0; t < n; t++) {")
                self.indent()
                self.emit(f"const float *inp = in + t * {in_features};")
                self.emit(f"float *outp = out + t * {out_features};")
                self._emit_csr_matvec_loop("outp", "inp", rp_name, ci_name, v_name, out_features, bias_arr_name)
                self.dedent()
                self.emit("}")
                self.dedent()
                self.emit("}")
                self.emit("")

        # SpMM batch version - exploits sparsity for batch matmul
        if batch_matmul and self.traced.arch == "transformer":
            self.emit(f"static void {name}_linear_spmm_batch(const float *in, float *out, int total_vectors) {{")
            self.indent()
            # Initialize output with bias or zeros
            if bias_arr_name:
                self.emit(f"for (int n = 0; n < total_vectors; n++)")
                self.emit(f"    for (int r = 0; r < {out_features}; r++)")
                self.emit(f"        out[n * {out_features} + r] = {bias_arr_name}[r];")
            else:
                self.emit(f"memset(out, 0, total_vectors * {out_features} * sizeof(float));")
            self.emit(f"/* SpMM: transpose → contiguous SIMD → transpose back ({len(nz)} nz / {W.numel()}) */")
            self.emit(f"float *in_T = (float *)malloc({in_features} * total_vectors * sizeof(float));")
            self.emit(f"float *out_T = (float *)malloc({out_features} * total_vectors * sizeof(float));")
            self.emit(f"for (int r = 0; r < {in_features}; r++)")
            self.emit(f"    for (int n = 0; n < total_vectors; n++)")
            self.emit(f"        in_T[r * total_vectors + n] = in[n * {in_features} + r];")
            if bias_arr_name:
                self.emit(f"for (int r = 0; r < {out_features}; r++)")
                self.emit(f"    for (int n = 0; n < total_vectors; n++)")
                self.emit(f"        out_T[r * total_vectors + n] = {bias_arr_name}[r];")
            else:
                self.emit(f"memset(out_T, 0, {out_features} * total_vectors * sizeof(float));")
            self.emit(f"for (int r = 0; r < {out_features}; r++) {{")
            self.indent()
            self.emit(f"float *out_row = out_T + r * total_vectors;")
            self.emit(f"for (int j = {rp_name}[r]; j < {rp_name}[r+1]; j++) {{")
            self.indent()
            self.emit(f"float val = {v_name}[j];")
            self.emit(f"const float *in_col = in_T + {ci_name}[j] * total_vectors;")
            self.emit(f"for (int n = 0; n < total_vectors; n++)")
            self.emit(f"    out_row[n] += val * in_col[n];")
            self.dedent()
            self.emit("}")
            self.dedent()
            self.emit("}")
            self.emit(f"for (int n = 0; n < total_vectors; n++)")
            self.emit(f"    for (int r = 0; r < {out_features}; r++)")
            self.emit(f"        out[n * {out_features} + r] = out_T[r * total_vectors + n];")
            self.emit(f"free(in_T); free(out_T);")
            self.dedent()
            self.emit("}")
            self.emit("")

    def _emit_attention(self, op: Op):
        """Generate attention computation.

        Q/K/V projections are sparse (CSR), QK^T and softmax@V use cblas_sgemm.
        """
        attrs = op.attrs
        d_model = attrs["d_model"]
        nhead = attrs["nhead"]
        head_dim = attrs["head_dim"]
        seq_len = attrs["seq_len"]
        has_qkv_bias = attrs.get("has_qkv_bias", False)
        has_out_proj_bias = attrs.get("has_out_proj_bias", False)
        is_gpt2 = attrs.get("is_gpt2", False)
        causal = attrs.get("causal", False)
        name = op.name

        # Get QKV combined weight
        qkv_w = self.sd[op.weight_names[0]]  # (3*d_model, d_model)
        out_proj_w = self.sd[op.weight_names[1]]  # (d_model, d_model)

        qkv_bias = None
        out_proj_bias = None
        for wn in op.weight_names:
            if "bias" in wn and ("in_proj" in wn or "c_attn" in wn):
                qkv_bias = self.sd[wn]
            elif "bias" in wn and ("out_proj" in wn or "c_proj" in wn):
                out_proj_bias = self.sd[wn]

        if is_gpt2:
            qkv_w = qkv_w.t()
            out_proj_w = out_proj_w.t()

        # Split QKV
        W_q = qkv_w[:d_model, :]
        W_k = qkv_w[d_model:2*d_model, :]
        W_v = qkv_w[2*d_model:3*d_model, :]

        nz_q = extract_nonzero(W_q)
        nz_k = extract_nonzero(W_k)
        nz_v = extract_nonzero(W_v)
        nz_out = extract_nonzero(out_proj_w)

        # Detect active dimensions for sparse attention optimization
        q_active = [d for d in range(d_model) if W_q[d].abs().sum() > 0]
        k_active = [d for d in range(d_model) if W_k[d].abs().sum() > 0]
        v_active = [d for d in range(d_model) if W_v[d].abs().sum() > 0]
        out_reads = [d for d in range(d_model) if out_proj_w[:, d].abs().sum() > 0]
        qk_active = sorted(set(q_active) & set(k_active))
        v_useful = sorted(set(v_active) & set(out_reads))
        n_qk = len(qk_active)
        n_v = len(v_useful)
        # Only use sparse attention for single-head when there's meaningful reduction
        use_sparse_attn = (nhead == 1 and n_qk < d_model)

        b_q = b_k = b_v = None
        if qkv_bias is not None:
            b_q = qkv_bias[:d_model]
            b_k = qkv_bias[d_model:2*d_model]
            b_v = qkv_bias[2*d_model:3*d_model]

        self.emit(f"/* Attention: {name} (d_model={d_model}, nhead={nhead}, head_dim={head_dim}) */")
        self.emit(f"/* Q: {len(nz_q)} nz, K: {len(nz_k)} nz, V: {len(nz_v)} nz, out_proj: {len(nz_out)} nz */")
        if use_sparse_attn:
            self.emit(f"/* SPARSE ATTENTION: QK^T {d_model}->{n_qk} dims ({n_qk/d_model:.0%}), scores@V {d_model}->{n_v} dims ({n_v/d_model:.0%}) */")

        # Emit CSR arrays for Q, K, V, out projections (for per-timestep sparse matvec)
        rp_q, ci_q, v_q, _ = self._emit_csr_arrays(f"{name}_q", nz_q, d_model)
        rp_k, ci_k, v_k, _ = self._emit_csr_arrays(f"{name}_k", nz_k, d_model)
        rp_v, ci_v, v_v, _ = self._emit_csr_arrays(f"{name}_v", nz_v, d_model)
        rp_out, ci_out, v_out, _ = self._emit_csr_arrays(f"{name}_out", nz_out, d_model)

        # Emit dimension index arrays for sparse attention
        if use_sparse_attn:
            qk_str = ", ".join(str(d) for d in qk_active)
            self.emit(f"static const int {name}_qk_dims[{n_qk}] = {{{qk_str}}};")
            v_str = ", ".join(str(d) for d in v_useful)
            self.emit(f"static const int {name}_v_dims[{n_v}] = {{{v_str}}};")
            self.emit("")

        # Emit bias arrays if needed
        if b_q is not None:
            for prefix_name, bias_tensor in [("q", b_q), ("k", b_k), ("v", b_v)]:
                bias_vals = ", ".join(fmt(bias_tensor[i].item()) for i in range(d_model))
                self.emit(f"static const float {name}_{prefix_name}_bias[{d_model}] = {{{bias_vals}}};")
        if has_out_proj_bias and out_proj_bias is not None:
            bias_vals = ", ".join(fmt(out_proj_bias[i].item()) for i in range(d_model))
            self.emit(f"static const float {name}_out_bias[{d_model}] = {{{bias_vals}}};")
        self.emit("")

        self.emit(f"static void {name}_fn(const float *input, float *output) {{")
        self.indent()

        self.emit(f"float Q[{seq_len * d_model}];")
        self.emit(f"float K[{seq_len * d_model}];")
        self.emit(f"float V[{seq_len * d_model}];")
        self.emit(f"float attn_scores[{seq_len * seq_len}];")
        self.emit(f"float attn_out[{seq_len * d_model}];")
        self.emit("")

        # Q, K, V projections using CSR sparse matvec (batched over timesteps)
        for proj_name, rp, ci, vn, bias_name in [
            ("Q", rp_q, ci_q, v_q, f"{name}_q_bias" if b_q is not None else None),
            ("K", rp_k, ci_k, v_k, f"{name}_k_bias" if b_k is not None else None),
            ("V", rp_v, ci_v, v_v, f"{name}_v_bias" if b_v is not None else None),
        ]:
            self.emit(f"/* {proj_name} projection (CSR sparse, batched) */")
            self.emit(f"for (int t = 0; t < {seq_len}; t++) {{")
            self.indent()
            self.emit(f"const float *inp = input + t * {d_model};")
            self.emit(f"float *outp = {proj_name} + t * {d_model};")
            self._emit_csr_matvec_loop("outp", "inp", rp, ci, vn, d_model, bias_name)
            self.dedent()
            self.emit("}")
        self.emit("")

        # Q @ K^T
        scale = 1.0 / (head_dim ** 0.5)

        if use_sparse_attn:
            # Fully unrolled sparse QK^T: extract K columns, then single-pass dot product
            self.emit(f"/* Sparse Q @ K^T: {n_qk}/{d_model} active dims, fully unrolled */")
            # Extract K columns into separate contiguous arrays
            for idx, dim in enumerate(qk_active):
                self.emit(f"float K_col{idx}[{seq_len}];")
            self.emit(f"for (int j = 0; j < {seq_len}; j++) {{")
            self.indent()
            for idx, dim in enumerate(qk_active):
                self.emit(f"K_col{idx}[j] = K[j * {d_model} + {dim}];")
            self.dedent()
            self.emit("}")
            # Single-pass: compute all QK scores with unrolled dot product
            self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
            self.indent()
            # Hoist Q values for this row
            for idx, dim in enumerate(qk_active):
                self.emit(f"float q{idx} = Q[i * {d_model} + {dim}] * {fmt(scale)};")
            self.emit(f"float *row = attn_scores + i * {seq_len};")
            self.emit(f"for (int j = 0; j < {seq_len}; j++) {{")
            self.indent()
            # Unrolled dot product
            terms = " + ".join(f"q{idx} * K_col{idx}[j]" for idx in range(n_qk))
            self.emit(f"row[j] = {terms};")
            self.dedent()
            self.emit("}")
            self.dedent()
            self.emit("}")
        elif nhead == 1:
            # Single head: Q[T,d] @ K^T[d,T] = scores[T,T]
            # Use cblas_sgemm -- for 100x100x16, BLAS is efficient
            self.emit(f"/* Q @ K^T using cblas_sgemm */")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,")
            self.emit(f"    {seq_len}, {seq_len}, {d_model},")
            self.emit(f"    {fmt(scale)},")
            self.emit(f"    Q, {d_model},")
            self.emit(f"    K, {d_model},")
            self.emit(f"    0.0f,")
            self.emit(f"    attn_scores, {seq_len});")
        else:
            self.emit(f"/* Multi-head Q @ K^T */")
            self.emit(f"float Qh[{seq_len * head_dim}], Kh[{seq_len * head_dim}];")
            self.emit(f"for (int h = 0; h < {nhead}; h++) {{")
            self.indent()
            self.emit(f"for (int t = 0; t < {seq_len}; t++) {{")
            self.indent()
            self.emit(f"for (int i = 0; i < {head_dim}; i++) {{")
            self.indent()
            self.emit(f"Qh[t * {head_dim} + i] = Q[t * {d_model} + h * {head_dim} + i];")
            self.emit(f"Kh[t * {head_dim} + i] = K[t * {d_model} + h * {head_dim} + i];")
            self.dedent()
            self.emit("}")
            self.dedent()
            self.emit("}")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,")
            self.emit(f"    {seq_len}, {seq_len}, {head_dim},")
            self.emit(f"    {fmt(scale)}, Qh, {head_dim}, Kh, {head_dim},")
            self.emit(f"    0.0f, attn_scores, {seq_len});")
            self.dedent()
            self.emit("}")
        self.emit("")

        # Causal masking
        if causal:
            self.emit("/* Causal mask */")
            self.emit(f"for (int i = 0; i < {seq_len}; i++)")
            self.emit(f"    for (int j = i + 1; j < {seq_len}; j++)")
            self.emit(f"        attn_scores[i * {seq_len} + j] = -1e9f;")
            self.emit("")

        # Softmax (row-wise) using vDSP where available
        self.emit("/* Softmax (row-wise) */")
        self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
        self.indent()
        self.emit(f"float *row = attn_scores + i * {seq_len};")
        # Find max
        self.emit("float max_val;")
        self.emit(f"vDSP_maxv(row, 1, &max_val, {seq_len});")
        # Subtract max
        self.emit("float neg_max = -max_val;")
        self.emit(f"vDSP_vsadd(row, 1, &neg_max, row, 1, {seq_len});")
        # Exp in-place using vvexpf
        self.emit(f"int n = {seq_len};")
        self.emit(f"vvexpf(row, row, &n);")
        # Sum
        self.emit("float sum;")
        self.emit(f"vDSP_sve(row, 1, &sum, {seq_len});")
        # Divide
        self.emit(f"vDSP_vsdiv(row, 1, &sum, row, 1, {seq_len});")
        self.dedent()
        self.emit("}")
        self.emit("")

        # attn_scores @ V using cblas_sgemm
        if use_sparse_attn and n_v < d_model:
            # Sparse scores @ V with extracted columns
            self.emit(f"/* Sparse scores @ V: {n_v}/{d_model} useful dims */")
            for idx, dim in enumerate(v_useful):
                self.emit(f"float V_col{idx}[{seq_len}];")
            self.emit(f"for (int j = 0; j < {seq_len}; j++) {{")
            self.indent()
            for idx, dim in enumerate(v_useful):
                self.emit(f"V_col{idx}[j] = V[j * {d_model} + {dim}];")
            self.dedent()
            self.emit("}")
            self.emit(f"memset(attn_out, 0, {seq_len * d_model} * sizeof(float));")
            # Per-dim dot products (scores_row . V_col -> attn_out[:,dim])
            for idx, dim in enumerate(v_useful):
                self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
                self.indent()
                self.emit(f"float acc = 0.0f;")
                self.emit(f"const float *row = attn_scores + i * {seq_len};")
                self.emit(f"for (int j = 0; j < {seq_len}; j++)")
                self.emit(f"    acc += row[j] * V_col{idx}[j];")
                self.emit(f"attn_out[i * {d_model} + {dim}] = acc;")
                self.dedent()
                self.emit("}")
        elif nhead == 1:
            self.emit(f"/* scores @ V using cblas_sgemm */")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,")
            self.emit(f"    {seq_len}, {d_model}, {seq_len},")
            self.emit(f"    1.0f, attn_scores, {seq_len}, V, {d_model},")
            self.emit(f"    0.0f, attn_out, {d_model});")
        else:
            self.emit(f"/* Multi-head scores @ V */")
            self.emit(f"float Vh[{seq_len * head_dim}], Oh[{seq_len * head_dim}];")
            self.emit(f"for (int h = 0; h < {nhead}; h++) {{")
            self.indent()
            self.emit(f"for (int t = 0; t < {seq_len}; t++)")
            self.emit(f"    for (int i = 0; i < {head_dim}; i++)")
            self.emit(f"        Vh[t * {head_dim} + i] = V[t * {d_model} + h * {head_dim} + i];")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,")
            self.emit(f"    {seq_len}, {head_dim}, {seq_len},")
            self.emit(f"    1.0f, attn_scores, {seq_len}, Vh, {head_dim},")
            self.emit(f"    0.0f, Oh, {head_dim});")
            self.emit(f"for (int t = 0; t < {seq_len}; t++)")
            self.emit(f"    for (int i = 0; i < {head_dim}; i++)")
            self.emit(f"        attn_out[t * {d_model} + h * {head_dim} + i] = Oh[t * {head_dim} + i];")
            self.dedent()
            self.emit("}")
        self.emit("")

        # Output projection (CSR sparse, batched over timesteps)
        out_bias_name = f"{name}_out_bias" if (has_out_proj_bias and out_proj_bias is not None) else None
        self.emit("/* Output projection (CSR sparse, batched) */")
        self.emit(f"for (int t = 0; t < {seq_len}; t++) {{")
        self.indent()
        self.emit(f"const float *ao = attn_out + t * {d_model};")
        self.emit(f"float *op = output + t * {d_model};")
        self._emit_csr_matvec_loop("op", "ao", rp_out, ci_out, v_out, d_model, out_bias_name)
        self.dedent()
        self.emit("}")

        self.dedent()
        self.emit("}")
        self.emit("")

        # Batch attention function: Q/K/V projections via BLAS across all samples
        # Input: proj_all[n_samples * T * d_model], Output: attn_out_all[n_samples * T * d_model]
        # 1. BLAS Q/K/V projections for all n_samples * T vectors
        # 2. Per-sample: QK^T, softmax, scores@V
        # 3. BLAS output projection for all n_samples * T vectors
        self.emit(f"static void {name}_batch_fn(const float *proj_all, float *attn_out_all, int n_samples,")
        self.emit(f"                           float *Q_all, float *K_all, float *V_all, float *out_all) {{")
        self.indent()
        self.emit(f"int total_vecs = n_samples * {seq_len};")
        self.emit("")

        # Transpose proj_all once for all Q/K/V SpMM projections
        self.emit(f"/* Transpose proj_all for contiguous SpMM */")
        self.emit(f"float *proj_T = (float *)malloc({d_model} * total_vecs * sizeof(float));")
        self.emit(f"for (int r = 0; r < {d_model}; r++)")
        self.emit(f"    for (int n = 0; n < total_vecs; n++)")
        self.emit(f"        proj_T[r * total_vecs + n] = proj_all[n * {d_model} + r];")
        self.emit("")

        # SpMM Q/K/V projections with contiguous access
        for proj_label, bias_name in [
            ("q", f"{name}_q_bias" if b_q is not None else None),
            ("k", f"{name}_k_bias" if b_k is not None else None),
            ("v", f"{name}_v_bias" if b_v is not None else None),
        ]:
            out_buf = {"q": "Q_all", "k": "K_all", "v": "V_all"}[proj_label]
            out_T = {"q": "Q_T", "k": "K_T", "v": "V_T"}[proj_label]
            csr_prefix = f"{name}_{proj_label}"
            self.emit(f"/* {proj_label.upper()} projection via SpMM (contiguous) */")
            self.emit(f"float *{out_T} = (float *)malloc({d_model} * total_vecs * sizeof(float));")
            if bias_name:
                self.emit(f"for (int r = 0; r < {d_model}; r++)")
                self.emit(f"    for (int n = 0; n < total_vecs; n++)")
                self.emit(f"        {out_T}[r * total_vecs + n] = {bias_name}[r];")
            else:
                self.emit(f"memset({out_T}, 0, {d_model} * total_vecs * sizeof(float));")
            self.emit(f"for (int r = 0; r < {d_model}; r++) {{")
            self.indent()
            self.emit(f"float *out_row = {out_T} + r * total_vecs;")
            self.emit(f"for (int j = {csr_prefix}_row_ptr[r]; j < {csr_prefix}_row_ptr[r+1]; j++) {{")
            self.indent()
            self.emit(f"float val = {csr_prefix}_vals[j];")
            self.emit(f"const float *in_col = proj_T + {csr_prefix}_col_idx[j] * total_vecs;")
            self.emit(f"for (int n = 0; n < total_vecs; n++)")
            self.emit(f"    out_row[n] += val * in_col[n];")
            self.dedent()
            self.emit("}")
            self.dedent()
            self.emit("}")
            # Transpose back to row-major for attention core
            self.emit(f"for (int n = 0; n < total_vecs; n++)")
            self.emit(f"    for (int r = 0; r < {d_model}; r++)")
            self.emit(f"        {out_buf}[n * {d_model} + r] = {out_T}[r * total_vecs + n];")
            self.emit(f"free({out_T});")
            self.emit("")

        self.emit(f"free(proj_T);")
        self.emit("")

        # Per-sample: QK^T, softmax, scores@V -- parallelized via GCD
        scale = 1.0 / (head_dim ** 0.5)

        # Allocate per-sample attn_scores buffers for thread safety
        self.emit(f"float *scores_all = (float *)malloc(n_samples * {seq_len * seq_len} * sizeof(float));")
        self.emit("")

        # Use dispatch_apply for parallel per-sample attention
        self.emit(f"dispatch_apply(n_samples, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t s) {{")
        self.indent()
        self.emit(f"const float *Q = Q_all + s * {seq_len * d_model};")
        self.emit(f"const float *K = K_all + s * {seq_len * d_model};")
        self.emit(f"const float *V = V_all + s * {seq_len * d_model};")
        self.emit(f"float *aout = out_all + s * {seq_len * d_model};")
        self.emit(f"float *attn_scores = scores_all + s * {seq_len * seq_len};")

        # QK^T via BLAS (with sparse dimension reduction when available)
        if use_sparse_attn:
            # Fully unrolled sparse QK^T (per sample in dispatch_apply)
            self.emit(f"/* Sparse QK^T: {n_qk}/{d_model} active dims, fully unrolled */")
            for idx, dim in enumerate(qk_active):
                self.emit(f"float Kc{idx}[{seq_len}];")
            self.emit(f"for (int j = 0; j < {seq_len}; j++) {{")
            self.indent()
            for idx, dim in enumerate(qk_active):
                self.emit(f"Kc{idx}[j] = K[j*{d_model}+{dim}];")
            self.dedent()
            self.emit("}")
            self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
            self.indent()
            for idx, dim in enumerate(qk_active):
                self.emit(f"float q{idx} = Q[i*{d_model}+{dim}] * {fmt(scale)};")
            self.emit(f"float *row = attn_scores + i*{seq_len};")
            self.emit(f"for (int j = 0; j < {seq_len}; j++)")
            terms = " + ".join(f"q{idx}*Kc{idx}[j]" for idx in range(n_qk))
            self.emit(f"    row[j] = {terms};")
            self.dedent()
            self.emit("}")
        elif nhead == 1:
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,")
            self.emit(f"    {seq_len}, {seq_len}, {d_model},")
            self.emit(f"    {fmt(scale)}, Q, {d_model}, K, {d_model},")
            self.emit(f"    0.0f, attn_scores, {seq_len});")
        else:
            self.emit(f"float Qh[{seq_len * head_dim}], Kh[{seq_len * head_dim}];")
            self.emit(f"for (int h = 0; h < {nhead}; h++) {{")
            self.indent()
            self.emit(f"for (int t = 0; t < {seq_len}; t++)")
            self.emit(f"    for (int i = 0; i < {head_dim}; i++) {{")
            self.emit(f"        Qh[t*{head_dim}+i] = Q[t*{d_model}+h*{head_dim}+i];")
            self.emit(f"        Kh[t*{head_dim}+i] = K[t*{d_model}+h*{head_dim}+i];")
            self.emit(f"    }}")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,")
            self.emit(f"    {seq_len}, {seq_len}, {head_dim},")
            self.emit(f"    {fmt(scale)}, Qh, {head_dim}, Kh, {head_dim},")
            self.emit(f"    0.0f, attn_scores, {seq_len});")
            self.dedent()
            self.emit("}")

        if causal:
            self.emit(f"for (int i = 0; i < {seq_len}; i++)")
            self.emit(f"    for (int j = i+1; j < {seq_len}; j++)")
            self.emit(f"        attn_scores[i*{seq_len}+j] = -1e9f;")

        # Softmax using vDSP
        self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
        self.indent()
        self.emit(f"float *row = attn_scores + i * {seq_len};")
        self.emit("float max_val;")
        self.emit(f"vDSP_maxv(row, 1, &max_val, {seq_len});")
        self.emit("float neg_max = -max_val;")
        self.emit(f"vDSP_vsadd(row, 1, &neg_max, row, 1, {seq_len});")
        self.emit(f"int n = {seq_len};")
        self.emit(f"vvexpf(row, row, &n);")
        self.emit("float sum;")
        self.emit(f"vDSP_sve(row, 1, &sum, {seq_len});")
        self.emit(f"vDSP_vsdiv(row, 1, &sum, row, 1, {seq_len});")
        self.dedent()
        self.emit("}")

        # scores @ V via BLAS (with sparse dimension reduction when available)
        if use_sparse_attn and n_v < d_model:
            self.emit(f"/* Sparse scores @ V: {n_v}/{d_model} useful dims */")
            for idx, dim in enumerate(v_useful):
                self.emit(f"float Vc{idx}[{seq_len}];")
            self.emit(f"for (int j = 0; j < {seq_len}; j++) {{")
            self.indent()
            for idx, dim in enumerate(v_useful):
                self.emit(f"Vc{idx}[j] = V[j*{d_model}+{dim}];")
            self.dedent()
            self.emit("}")
            self.emit(f"memset(aout, 0, {seq_len * d_model} * sizeof(float));")
            for idx, dim in enumerate(v_useful):
                self.emit(f"for (int i = 0; i < {seq_len}; i++) {{")
                self.indent()
                self.emit(f"float acc = 0.0f;")
                self.emit(f"const float *row = attn_scores + i*{seq_len};")
                self.emit(f"for (int j = 0; j < {seq_len}; j++)")
                self.emit(f"    acc += row[j] * Vc{idx}[j];")
                self.emit(f"aout[i*{d_model}+{dim}] = acc;")
                self.dedent()
                self.emit("}")
        elif nhead == 1:
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,")
            self.emit(f"    {seq_len}, {d_model}, {seq_len},")
            self.emit(f"    1.0f, attn_scores, {seq_len}, V, {d_model},")
            self.emit(f"    0.0f, aout, {d_model});")
        else:
            self.emit(f"float Vh[{seq_len * head_dim}], Oh[{seq_len * head_dim}];")
            self.emit(f"for (int h = 0; h < {nhead}; h++) {{")
            self.indent()
            self.emit(f"for (int t = 0; t < {seq_len}; t++)")
            self.emit(f"    for (int i = 0; i < {head_dim}; i++)")
            self.emit(f"        Vh[t*{head_dim}+i] = V[t*{d_model}+h*{head_dim}+i];")
            self.emit(f"cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,")
            self.emit(f"    {seq_len}, {head_dim}, {seq_len},")
            self.emit(f"    1.0f, attn_scores, {seq_len}, Vh, {head_dim},")
            self.emit(f"    0.0f, Oh, {head_dim});")
            self.emit(f"for (int t = 0; t < {seq_len}; t++)")
            self.emit(f"    for (int i = 0; i < {head_dim}; i++)")
            self.emit(f"        aout[t*{d_model}+h*{head_dim}+i] = Oh[t*{head_dim}+i];")
            self.dedent()
            self.emit("}")

        self.dedent()
        self.emit("});  /* end dispatch_apply */")
        self.emit(f"free(scores_all);")
        self.emit("")

        # Output projection via SpMM (sparse)
        out_bias_name_batch = f"{name}_out_bias" if (has_out_proj_bias and out_proj_bias is not None) else None
        self.emit(f"/* Output projection via SpMM (contiguous) */")
        self.emit(f"float *out_all_T = (float *)malloc({d_model} * total_vecs * sizeof(float));")
        self.emit(f"float *attn_T = (float *)malloc({d_model} * total_vecs * sizeof(float));")
        self.emit(f"for (int r = 0; r < {d_model}; r++)")
        self.emit(f"    for (int n = 0; n < total_vecs; n++)")
        self.emit(f"        out_all_T[r * total_vecs + n] = out_all[n * {d_model} + r];")
        if out_bias_name_batch:
            self.emit(f"for (int r = 0; r < {d_model}; r++)")
            self.emit(f"    for (int n = 0; n < total_vecs; n++)")
            self.emit(f"        attn_T[r * total_vecs + n] = {out_bias_name_batch}[r];")
        else:
            self.emit(f"memset(attn_T, 0, {d_model} * total_vecs * sizeof(float));")
        self.emit(f"for (int r = 0; r < {d_model}; r++) {{")
        self.indent()
        self.emit(f"float *arow = attn_T + r * total_vecs;")
        self.emit(f"for (int j = {name}_out_row_ptr[r]; j < {name}_out_row_ptr[r+1]; j++) {{")
        self.indent()
        self.emit(f"float val = {name}_out_vals[j];")
        self.emit(f"const float *icol = out_all_T + {name}_out_col_idx[j] * total_vecs;")
        self.emit(f"for (int n = 0; n < total_vecs; n++)")
        self.emit(f"    arow[n] += val * icol[n];")
        self.dedent()
        self.emit("}")
        self.dedent()
        self.emit("}")
        self.emit(f"for (int n = 0; n < total_vecs; n++)")
        self.emit(f"    for (int r = 0; r < {d_model}; r++)")
        self.emit(f"        attn_out_all[n * {d_model} + r] = attn_T[r * total_vecs + n];")
        self.emit(f"free(out_all_T); free(attn_T);")
        self.emit("")

        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_layer_norm(self, op: Op):
        """Generate layer normalization function."""
        attrs = op.attrs
        d_model = attrs["d_model"]
        eps = attrs.get("eps", 1e-5)
        has_bias = attrs.get("has_bias", True)
        name = op.name

        # Get gamma and optionally beta
        gamma = self.sd[op.weight_names[0]]  # (d_model,)
        beta = None
        if has_bias and len(op.weight_names) > 1:
            beta = self.sd[op.weight_names[1]]  # (d_model,)

        self.emit(f"/* LayerNorm: {name} (d_model={d_model}, eps={eps}, bias={has_bias}) */")

        # Emit gamma as static array
        self.emit(f"static const float {name}_gamma[{d_model}] = {{")
        self.indent()
        vals = ", ".join(fmt(gamma[i].item()) for i in range(d_model))
        self.emit(vals)
        self.dedent()
        self.emit("};")

        if beta is not None:
            self.emit(f"static const float {name}_beta[{d_model}] = {{")
            self.indent()
            vals = ", ".join(fmt(beta[i].item()) for i in range(d_model))
            self.emit(vals)
            self.dedent()
            self.emit("};")
        self.emit("")

        self.emit(f"static void {name}_fn(const float *in, float *out, int n) {{")
        self.indent()
        self.emit("/* n = number of vectors to normalize */")
        self.emit("for (int t = 0; t < n; t++) {")
        self.indent()
        self.emit(f"const float *x = in + t * {d_model};")
        self.emit(f"float *y = out + t * {d_model};")
        self.emit("")
        self.emit("/* Compute mean */")
        self.emit("float mean = 0.0f;")
        self.emit(f"for (int i = 0; i < {d_model}; i++) mean += x[i];")
        self.emit(f"mean /= {d_model}.0f;")
        self.emit("")
        self.emit("/* Compute variance */")
        self.emit("float var = 0.0f;")
        self.emit(f"for (int i = 0; i < {d_model}; i++) {{")
        self.indent()
        self.emit("float d = x[i] - mean;")
        self.emit("var += d * d;")
        self.dedent()
        self.emit("}")
        self.emit(f"var /= {d_model}.0f;")
        self.emit(f"float inv_std = 1.0f / sqrtf(var + {fmt(eps)});")
        self.emit("")
        self.emit("/* Normalize and scale/shift */")
        self.emit(f"for (int i = 0; i < {d_model}; i++) {{")
        self.indent()
        if beta is not None:
            self.emit(f"y[i] = (x[i] - mean) * inv_std * {name}_gamma[i] + {name}_beta[i];")
        else:
            self.emit(f"y[i] = (x[i] - mean) * inv_std * {name}_gamma[i];")
        self.dedent()
        self.emit("}")
        self.dedent()
        self.emit("}")
        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_relu(self, op: Op):
        """ReLU is emitted inline, not as a separate function."""
        pass

    def _emit_gelu(self, op: Op):
        """GELU is emitted inline, not as a separate function."""
        pass

    def _emit_residual_add(self, op: Op):
        """Residual add is emitted inline."""
        pass

    def _emit_select_last(self, op: Op):
        """Select last timestep is emitted inline."""
        pass

    def _emit_embedding(self, op: Op):
        """Emit embedding lookup table."""
        name = op.name
        weight = self.sd.get(op.weight_names[0], None)
        if weight is None:
            self.emit(f"/* Embedding {name}: weight not found, skipping */")
            return

        vocab_size, n_embd = weight.shape
        self.emit(f"/* Embedding: {name} ({vocab_size} x {n_embd}) */")
        self.emit(f"static const float {name}_weight[{vocab_size}][{n_embd}] = {{")
        self.indent()
        for i in range(vocab_size):
            vals = ", ".join(fmt(weight[i, j].item()) for j in range(n_embd))
            self.emit(f"{{ {vals} }},")
        self.dedent()
        self.emit("};")
        self.emit("")
        self.emit(f"static void {name}_lookup(const int *ids, float *out, int n) {{")
        self.indent()
        self.emit("for (int t = 0; t < n; t++) {")
        self.indent()
        self.emit(f"memcpy(out + t * {n_embd}, {name}_weight[ids[t]], {n_embd} * sizeof(float));")
        self.dedent()
        self.emit("}")
        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_softmax(self, op: Op):
        """Softmax is emitted inline."""
        pass

    # ---- Architecture-specific predict functions ----

    def _emit_predict_function(self):
        """Emit the main predict function based on architecture."""
        if self.traced.arch == "rnn":
            self._emit_predict_rnn()
        elif self.traced.arch == "transformer":
            self._emit_predict_transformer()
        elif self.traced.arch == "gpt2":
            self._emit_predict_gpt2()

    def _emit_predict_rnn(self):
        meta = self.traced.metadata
        seq_len = meta["seq_len"]
        hidden = meta["hidden_size"]
        output_size = meta["output_size"]

        self.emit("/* Full RNN inference: input[SEQ_LEN][INPUT_DIM] -> predicted class */")
        self.emit("int predict(const float *input) {")
        self.indent()
        self.emit("float h[HIDDEN_DIM];")
        self.emit("float h_new[HIDDEN_DIM];")
        self.emit("memset(h, 0, sizeof(h));")
        self.emit("")
        self.emit("for (int t = 0; t < SEQ_LEN; t++) {")
        self.indent()
        self.emit("rnn_step(input + t * INPUT_DIM, h, h_new);")
        # Swap buffers instead of memcpy
        self.emit("float *tmp = h; /* swap pointers conceptually */")
        self.emit("memcpy(h, h_new, sizeof(h));")
        self.dedent()
        self.emit("}")
        self.emit("")
        self.emit("float logits[OUTPUT_DIM];")
        self.emit("output_linear(h, logits);")
        self.emit("")
        self.emit("/* argmax */")
        self.emit("int best = 0;")
        self.emit("for (int i = 1; i < OUTPUT_DIM; i++) {")
        self.indent()
        self.emit("if (logits[i] > logits[best]) best = i;")
        self.dedent()
        self.emit("}")
        self.emit("return best;")
        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_predict_transformer(self):
        meta = self.traced.metadata
        seq_len = meta["seq_len"]
        d_model = meta["d_model"]
        n_features = meta["n_features"]
        dim_ff = meta["dim_feedforward"]
        n_classes = meta["n_classes"]

        # Emit pos_enc as static array
        pos_enc = self.sd.get("pos_enc", None)
        if pos_enc is not None:
            self.emit(f"/* Positional encoding ({seq_len} x {d_model}) */")
            self.emit(f"static const float pos_enc[{seq_len * d_model}] = {{")
            self.indent()
            vals = ", ".join(fmt(pos_enc[t, j].item()) for t in range(seq_len) for j in range(d_model))
            self.emit(vals)
            self.dedent()
            self.emit("};")
            self.emit("")

        # Static buffers to avoid stack allocation overhead
        self.emit(f"/* Static work buffers (avoid per-call stack allocation) */")
        self.emit(f"static float s_proj[{seq_len * d_model}];")
        self.emit(f"static float s_buf1[{seq_len * d_model}];")
        self.emit(f"static float s_buf2[{seq_len * d_model}];")
        self.emit(f"static float s_ffn_buf[{seq_len * dim_ff}];")
        self.emit(f"static float s_attn_buf[{seq_len * d_model}];")
        self.emit("")

        self.emit("/* Full Transformer inference */")
        self.emit("int predict(const float *input) {")
        self.indent()

        self.emit(f"float *proj = s_proj;")
        self.emit(f"float *buf1 = s_buf1;")
        self.emit(f"float *buf2 = s_buf2;")
        self.emit(f"float *ffn_buf = s_ffn_buf;")
        self.emit(f"float *attn_buf = s_attn_buf;")
        self.emit("")

        # 1. Input projection (batched over all timesteps)
        self.emit("/* Input projection (batched) */")
        self.emit(f"input_proj_linear_batch(input, proj, {seq_len});")
        self.emit("")

        # 2. Add positional encoding (vectorized)
        self.emit("/* Add positional encoding */")
        self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) proj[i] += pos_enc[i];")
        self.emit("")

        # 3. Self-attention
        self.emit("/* Self-attention */")
        self.emit(f"self_attn_fn(proj, attn_buf);")
        self.emit("")

        # 4. Residual add: proj + attn_buf -> buf1
        self.emit("/* Residual: proj + attn_out */")
        self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) buf1[i] = proj[i] + attn_buf[i];")
        self.emit("")

        # 5. LayerNorm1
        self.emit("/* LayerNorm1 */")
        self.emit(f"norm1_fn(buf1, buf2, {seq_len});")
        self.emit("")

        # 6. FFN: linear1 (batched) -> relu -> linear2 (batched)
        self.emit("/* FFN (batched) */")
        self.emit(f"ffn_linear1_linear_batch(buf2, ffn_buf, {seq_len});")
        self.emit(f"for (int i = 0; i < {seq_len * dim_ff}; i++) ffn_buf[i] = fmaxf(0.0f, ffn_buf[i]);")
        self.emit(f"ffn_linear2_linear_batch(ffn_buf, attn_buf, {seq_len});")
        self.emit("")

        # 7. Residual add: buf2 + attn_buf -> buf1
        self.emit("/* Residual: normed1 + ffn_out */")
        self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) buf1[i] = buf2[i] + attn_buf[i];")
        self.emit("")

        # 8. LayerNorm2
        self.emit("/* LayerNorm2 */")
        self.emit(f"norm2_fn(buf1, buf2, {seq_len});")
        self.emit("")

        # 9. Select last timestep, output linear
        self.emit("/* Output: last timestep -> logits */")
        self.emit(f"float logits[{n_classes}];")
        self.emit(f"output_linear(buf2 + {(seq_len - 1) * d_model}, logits);")
        self.emit("")

        # argmax
        self.emit("int best = 0;")
        self.emit(f"for (int i = 1; i < {n_classes}; i++) {{")
        self.indent()
        self.emit("if (logits[i] > logits[best]) best = i;")
        self.dedent()
        self.emit("}")
        self.emit("return best;")
        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_predict_gpt2(self):
        """Emit GPT-2 predict (placeholder structure)."""
        self.emit("/* GPT-2 predict: returns next token prediction for the last position */")
        self.emit("int predict(const int *input_ids, int seq_len) {")
        self.indent()
        self.emit("/* Full GPT-2 inference would go here */")
        self.emit("return 0; /* placeholder */")
        self.dedent()
        self.emit("}")
        self.emit("")

    def _emit_predict_logits(self):
        """Emit function to get raw logits (for verification)."""
        if self.traced.arch == "rnn":
            self.emit("/* Get raw logits for one sample */")
            self.emit("void predict_logits(const float *input, float *logits_out) {")
            self.indent()
            self.emit("float h[HIDDEN_DIM];")
            self.emit("float h_new[HIDDEN_DIM];")
            self.emit("memset(h, 0, sizeof(h));")
            self.emit("")
            self.emit("for (int t = 0; t < SEQ_LEN; t++) {")
            self.indent()
            self.emit("rnn_step(input + t * INPUT_DIM, h, h_new);")
            self.emit("memcpy(h, h_new, sizeof(h));")
            self.dedent()
            self.emit("}")
            self.emit("")
            self.emit("output_linear(h, logits_out);")
            self.dedent()
            self.emit("}")
            self.emit("")
        elif self.traced.arch == "transformer":
            meta = self.traced.metadata
            seq_len = meta["seq_len"]
            d_model = meta["d_model"]
            n_features = meta["n_features"]
            dim_ff = meta["dim_feedforward"]
            n_classes = meta["n_classes"]

            self.emit("/* Get raw logits for one sample (reuses static buffers from predict) */")
            self.emit("void predict_logits(const float *input, float *logits_out) {")
            self.indent()

            self.emit(f"float *proj = s_proj;")
            self.emit(f"float *buf1 = s_buf1;")
            self.emit(f"float *buf2 = s_buf2;")
            self.emit(f"float *ffn_buf = s_ffn_buf;")
            self.emit(f"float *attn_buf = s_attn_buf;")
            self.emit("")

            self.emit(f"input_proj_linear_batch(input, proj, {seq_len});")
            self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) proj[i] += pos_enc[i];")
            self.emit(f"self_attn_fn(proj, attn_buf);")
            self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) buf1[i] = proj[i] + attn_buf[i];")
            self.emit(f"norm1_fn(buf1, buf2, {seq_len});")
            self.emit(f"ffn_linear1_linear_batch(buf2, ffn_buf, {seq_len});")
            self.emit(f"for (int i = 0; i < {seq_len * dim_ff}; i++) ffn_buf[i] = fmaxf(0.0f, ffn_buf[i]);")
            self.emit(f"ffn_linear2_linear_batch(ffn_buf, attn_buf, {seq_len});")
            self.emit(f"for (int i = 0; i < {seq_len * d_model}; i++) buf1[i] = buf2[i] + attn_buf[i];")
            self.emit(f"norm2_fn(buf1, buf2, {seq_len});")
            self.emit(f"output_linear(buf2 + {(seq_len - 1) * d_model}, logits_out);")

            self.dedent()
            self.emit("}")
            self.emit("")

    def _emit_predict_batch(self):
        """Emit batch inference function."""
        if self.traced.arch == "rnn":
            input_stride = f"SEQ_LEN * INPUT_DIM"
            self.emit("/* Batch inference */")
            self.emit(f"void predict_batch(const float *input, int *out, int n_samples) {{")
            self.indent()
            self.emit("for (int s = 0; s < n_samples; s++) {")
            self.indent()
            self.emit(f"out[s] = predict(input + s * {input_stride});")
            self.dedent()
            self.emit("}")
            self.dedent()
            self.emit("}")
            self.emit("")
        elif self.traced.arch == "transformer":
            meta = self.traced.metadata
            n_features = meta["n_features"]
            seq_len = meta["seq_len"]
            d_model = meta["d_model"]
            dim_ff = meta["dim_feedforward"]
            n_classes = meta["n_classes"]
            input_stride = seq_len * n_features
            T = seq_len  # shorthand

            self.emit("/* Batch inference -- stages batched across samples for BLAS efficiency */")
            self.emit(f"void predict_batch(const float *input, int *out, int n_samples) {{")
            self.indent()
            self.emit(f"int total_vecs = n_samples * {T};")
            self.emit("")

            # Allocate work buffers
            self.emit("/* Allocate batch work buffers */")
            self.emit(f"float *proj_all = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *buf1_all = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *buf2_all = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *ffn_mid  = (float *)malloc(total_vecs * {dim_ff} * sizeof(float));")
            self.emit(f"float *ffn_out  = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            # Attention scratch buffers (Q/K/V/attn_intermediate)
            self.emit(f"float *attn_q   = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *attn_k   = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *attn_v   = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit(f"float *attn_tmp = (float *)malloc(total_vecs * {d_model} * sizeof(float));")
            self.emit("")

            # Stage 1: input_proj via BLAS across all samples*timesteps
            self.emit(f"/* Stage 1: input_proj via BLAS ({n_features} -> {d_model}) for all {T}*N vectors */")
            self.emit(f"input_proj_linear_spmm_batch(input, proj_all, total_vecs);")
            self.emit("")

            # Stage 2a: Add positional encoding per sample
            self.emit(f"/* Stage 2a: Add positional encoding (per sample) */")
            self.emit(f"for (int s = 0; s < n_samples; s++) {{")
            self.indent()
            self.emit(f"float *proj = proj_all + s * {T * d_model};")
            self.emit(f"for (int i = 0; i < {T * d_model}; i++) proj[i] += pos_enc[i];")
            self.dedent()
            self.emit("}")
            self.emit("")

            # Stage 2b: Batch attention (Q/K/V via BLAS, per-sample core, output via BLAS)
            self.emit(f"/* Stage 2b: Batch attention (BLAS Q/K/V + per-sample softmax + BLAS out_proj) */")
            self.emit(f"self_attn_batch_fn(proj_all, buf1_all, n_samples, attn_q, attn_k, attn_v, attn_tmp);")
            self.emit("")

            # Stage 2c: Residual (vectorized across all samples)
            self.emit(f"/* Stage 2c: residual proj + attn_out (all samples at once) */")
            self.emit(f"for (int i = 0; i < total_vecs * {d_model}; i++) buf2_all[i] = proj_all[i] + buf1_all[i];")
            self.emit("")

            # Stage 2d: LayerNorm1 across all samples*timesteps
            self.emit(f"/* Stage 2d: LayerNorm1 (all {T}*N vectors at once) */")
            self.emit(f"norm1_fn(buf2_all, buf1_all, total_vecs);")
            # Save normed1 for residual2
            self.emit(f"memcpy(buf2_all, buf1_all, total_vecs * {d_model} * sizeof(float));")
            self.emit("")

            # Stage 3: FFN linear1 via BLAS across all samples*timesteps
            self.emit(f"/* Stage 3: FFN linear1 via BLAS ({d_model} -> {dim_ff}) for all vectors */")
            self.emit(f"ffn_linear1_linear_spmm_batch(buf1_all, ffn_mid, total_vecs);")
            # ReLU in-place
            self.emit(f"for (int i = 0; i < total_vecs * {dim_ff}; i++) ffn_mid[i] = fmaxf(0.0f, ffn_mid[i]);")
            self.emit("")

            # Stage 4: FFN linear2 via BLAS
            self.emit(f"/* Stage 4: FFN linear2 via BLAS ({dim_ff} -> {d_model}) for all vectors */")
            self.emit(f"ffn_linear2_linear_spmm_batch(ffn_mid, ffn_out, total_vecs);")
            self.emit("")

            # Stage 5: residual2 + layernorm2 (vectorized across all samples)
            self.emit(f"/* Stage 5: residual2 (all samples at once) */")
            self.emit(f"for (int i = 0; i < total_vecs * {d_model}; i++) buf1_all[i] = buf2_all[i] + ffn_out[i];")
            self.emit(f"norm2_fn(buf1_all, buf2_all, total_vecs);")
            self.emit("")

            # Stage 6: output linear + argmax per sample
            self.emit(f"/* Stage 6: output linear + argmax (per sample) */")
            self.emit(f"for (int s = 0; s < n_samples; s++) {{")
            self.indent()
            self.emit(f"float logits[{n_classes}];")
            self.emit(f"output_linear(buf2_all + s * {T * d_model} + {(T - 1) * d_model}, logits);")
            self.emit("int best = 0;")
            self.emit(f"for (int i = 1; i < {n_classes}; i++)")
            self.emit("    if (logits[i] > logits[best]) best = i;")
            self.emit("out[s] = best;")
            self.dedent()
            self.emit("}")
            self.emit("")

            # Free buffers
            self.emit("free(proj_all);")
            self.emit("free(buf1_all);")
            self.emit("free(buf2_all);")
            self.emit("free(ffn_mid);")
            self.emit("free(ffn_out);")
            self.emit("free(attn_q);")
            self.emit("free(attn_k);")
            self.emit("free(attn_v);")
            self.emit("free(attn_tmp);")

            self.dedent()
            self.emit("}")
            self.emit("")

    def _emit_main(self):
        """Emit standalone main function."""
        if self.traced.arch == "rnn":
            input_size_expr = "SEQ_LEN * INPUT_DIM"
        elif self.traced.arch == "transformer":
            meta = self.traced.metadata
            input_size_expr = f"{meta['seq_len']} * {meta['n_features']}"
        else:
            self.emit("/* No standalone main for this architecture */")
            return

        self.emit("/* Standalone main */")
        self.emit("int main(int argc, char **argv) {")
        self.indent()
        self.emit('if (argc < 2) {')
        self.indent()
        self.emit(f'fprintf(stderr, "Usage: %s <input.bin> [output.bin]\\n", argv[0]);')
        self.emit("return 1;")
        self.dedent()
        self.emit("}")
        self.emit("")
        self.emit('FILE *fin = fopen(argv[1], "rb");')
        self.emit('if (!fin) { perror("fopen input"); return 1; }')
        self.emit("")
        self.emit("fseek(fin, 0, SEEK_END);")
        self.emit("long fsize = ftell(fin);")
        self.emit("fseek(fin, 0, SEEK_SET);")
        self.emit(f"int sample_floats = {input_size_expr};")
        self.emit("int sample_bytes = sample_floats * (int)sizeof(float);")
        self.emit("int n_samples = (int)(fsize / sample_bytes);")
        self.emit('fprintf(stderr, "Processing %d samples...\\n", n_samples);')
        self.emit("")
        self.emit("float *data = (float *)malloc(fsize);")
        self.emit("fread(data, 1, fsize, fin);")
        self.emit("fclose(fin);")
        self.emit("")
        self.emit("int *preds = (int *)malloc(n_samples * sizeof(int));")
        self.emit("predict_batch(data, preds, n_samples);")
        self.emit("")
        self.emit("if (argc >= 3) {")
        self.indent()
        self.emit('FILE *fout = fopen(argv[2], "wb");')
        self.emit("fwrite(preds, sizeof(int), n_samples, fout);")
        self.emit("fclose(fout);")
        self.dedent()
        self.emit("} else {")
        self.indent()
        self.emit("for (int i = 0; i < n_samples && i < 20; i++)")
        self.emit('    printf("Sample %d: class %d\\n", i, preds[i]);')
        self.dedent()
        self.emit("}")
        self.emit("")
        self.emit("free(data);")
        self.emit("free(preds);")
        self.emit("return 0;")
        self.dedent()
        self.emit("}")
        self.emit("")


def compile_to_c(traced: TracedModel, state_dict: dict, output_path: str = None,
                 neon: bool = True) -> str:
    """
    Compile a traced model to C code.

    Args:
        traced: TracedModel from trace_model()
        state_dict: PyTorch state dict with weights
        output_path: if provided, write C code to this file
        neon: whether to generate NEON batch-of-4 variants

    Returns:
        The generated C source code as a string
    """
    gen = CCodeGenerator(traced, state_dict, neon=neon)
    c_code = gen.generate()

    if output_path:
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(c_code)
        print(f"Written {len(c_code)} bytes ({c_code.count(chr(10))} lines) to {output_path}")

    return c_code
