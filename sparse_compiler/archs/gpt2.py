"""
GPT-2 architecture tracer.

Traces: token_embed + pos_embed -> N x {layer_norm -> attention -> residual
        -> layer_norm -> FFN(GELU) -> residual} -> layer_norm -> lm_head

Supports HuggingFace GPT2LMHeadModel.
"""

import torch
import torch.nn as nn
from sparse_compiler.trace import Op, TracedModel


def trace_gpt2(model: nn.Module, sample_input=None, **kwargs) -> TracedModel:
    """
    Trace a GPT-2 model.

    Args:
        model: HuggingFace GPT2LMHeadModel or similar
        n_layer: number of transformer layers (default: infer from model)
        n_head: number of attention heads (default: infer)
        n_embd: embedding dimension (default: infer)
        vocab_size: vocabulary size (default: infer)
        max_seq_len: maximum sequence length for compilation (default: 1024)
    """
    # Try to get config from model
    config = getattr(model, "config", None)

    n_layer = kwargs.get("n_layer", getattr(config, "n_layer", 12))
    n_head = kwargs.get("n_head", getattr(config, "n_head", 12))
    n_embd = kwargs.get("n_embd", getattr(config, "n_embd", 768))
    vocab_size = kwargs.get("vocab_size", getattr(config, "vocab_size", 50257))
    max_seq_len = kwargs.get("max_seq_len", getattr(config, "n_positions", 1024))

    head_dim = n_embd // n_head

    sd = model.state_dict() if hasattr(model, "state_dict") else {}

    ops = []

    # 1. Token embedding lookup
    ops.append(Op(
        op_type="embedding",
        name="wte",
        input_names=["input_ids"],
        output_names=["token_embeds"],
        weight_names=["transformer.wte.weight"],
        shapes={
            "weight": (vocab_size, n_embd),
            "output": (max_seq_len, n_embd),
        },
        attrs={"vocab_size": vocab_size, "n_embd": n_embd},
    ))

    # 2. Position embedding lookup
    ops.append(Op(
        op_type="embedding",
        name="wpe",
        input_names=["position_ids"],
        output_names=["pos_embeds"],
        weight_names=["transformer.wpe.weight"],
        shapes={
            "weight": (max_seq_len, n_embd),
            "output": (max_seq_len, n_embd),
        },
        attrs={"vocab_size": max_seq_len, "n_embd": n_embd},
    ))

    # 3. Add token + position embeddings
    ops.append(Op(
        op_type="residual_add",
        name="embed_add",
        input_names=["token_embeds", "pos_embeds"],
        output_names=["hidden"],
        shapes={"input": (max_seq_len, n_embd)},
    ))

    # 4. Transformer layers
    prev_output = "hidden"
    for i in range(n_layer):
        prefix = f"transformer.h.{i}"

        # 4a. LayerNorm 1
        ops.append(Op(
            op_type="layer_norm",
            name=f"layer{i}_ln1",
            input_names=[prev_output],
            output_names=[f"layer{i}_normed1"],
            weight_names=[f"{prefix}.ln_1.weight", f"{prefix}.ln_1.bias"],
            shapes={"input": (max_seq_len, n_embd)},
            attrs={"d_model": n_embd, "eps": 1e-5},
        ))

        # 4b. Attention (GPT-2 uses Conv1D for projections, but logically it's the same)
        # c_attn: (n_embd, 3*n_embd) — Q,K,V combined
        # c_proj: (n_embd, n_embd) — output projection
        attn_weights = [
            f"{prefix}.attn.c_attn.weight",
            f"{prefix}.attn.c_attn.bias",
            f"{prefix}.attn.c_proj.weight",
            f"{prefix}.attn.c_proj.bias",
        ]

        ops.append(Op(
            op_type="attention",
            name=f"layer{i}_attn",
            input_names=[f"layer{i}_normed1"],
            output_names=[f"layer{i}_attn_out"],
            weight_names=attn_weights,
            shapes={
                "input": (max_seq_len, n_embd),
                "c_attn_weight": (n_embd, 3 * n_embd),  # GPT-2 Conv1D is transposed
                "c_proj_weight": (n_embd, n_embd),
            },
            attrs={
                "d_model": n_embd,
                "nhead": n_head,
                "head_dim": head_dim,
                "seq_len": max_seq_len,
                "has_qkv_bias": True,
                "has_out_proj_bias": True,
                "is_gpt2": True,  # Conv1D uses transposed weight convention
                "causal": True,  # GPT-2 uses causal masking
            },
        ))

        # 4c. Residual add
        ops.append(Op(
            op_type="residual_add",
            name=f"layer{i}_attn_residual",
            input_names=[prev_output, f"layer{i}_attn_out"],
            output_names=[f"layer{i}_attn_residual_out"],
            shapes={"input": (max_seq_len, n_embd)},
        ))

        # 4d. LayerNorm 2
        ops.append(Op(
            op_type="layer_norm",
            name=f"layer{i}_ln2",
            input_names=[f"layer{i}_attn_residual_out"],
            output_names=[f"layer{i}_normed2"],
            weight_names=[f"{prefix}.ln_2.weight", f"{prefix}.ln_2.bias"],
            shapes={"input": (max_seq_len, n_embd)},
            attrs={"d_model": n_embd, "eps": 1e-5},
        ))

        # 4e. FFN: linear1 -> GELU -> linear2
        # GPT-2 MLP: c_fc (n_embd -> 4*n_embd), c_proj (4*n_embd -> n_embd)
        dim_ff = 4 * n_embd

        ops.append(Op(
            op_type="sparse_linear",
            name=f"layer{i}_ffn_fc",
            input_names=[f"layer{i}_normed2"],
            output_names=[f"layer{i}_ffn_hidden"],
            weight_names=[f"{prefix}.mlp.c_fc.weight", f"{prefix}.mlp.c_fc.bias"],
            shapes={
                "input": (max_seq_len, n_embd),
                "output": (max_seq_len, dim_ff),
                "weight": (n_embd, dim_ff),  # Conv1D: transposed
            },
            attrs={
                "in_features": n_embd,
                "out_features": dim_ff,
                "has_bias": True,
                "seq_len": max_seq_len,
                "batch_matmul": True,
                "is_gpt2_conv1d": True,
            },
        ))

        ops.append(Op(
            op_type="gelu",
            name=f"layer{i}_ffn_gelu",
            input_names=[f"layer{i}_ffn_hidden"],
            output_names=[f"layer{i}_ffn_activated"],
            shapes={"input": (max_seq_len, dim_ff)},
        ))

        ops.append(Op(
            op_type="sparse_linear",
            name=f"layer{i}_ffn_proj",
            input_names=[f"layer{i}_ffn_activated"],
            output_names=[f"layer{i}_ffn_out"],
            weight_names=[f"{prefix}.mlp.c_proj.weight", f"{prefix}.mlp.c_proj.bias"],
            shapes={
                "input": (max_seq_len, dim_ff),
                "output": (max_seq_len, n_embd),
                "weight": (dim_ff, n_embd),  # Conv1D: transposed
            },
            attrs={
                "in_features": dim_ff,
                "out_features": n_embd,
                "has_bias": True,
                "seq_len": max_seq_len,
                "batch_matmul": True,
                "is_gpt2_conv1d": True,
            },
        ))

        # 4f. Residual add
        ops.append(Op(
            op_type="residual_add",
            name=f"layer{i}_ffn_residual",
            input_names=[f"layer{i}_attn_residual_out", f"layer{i}_ffn_out"],
            output_names=[f"layer{i}_out"],
            shapes={"input": (max_seq_len, n_embd)},
        ))

        prev_output = f"layer{i}_out"

    # 5. Final LayerNorm
    ops.append(Op(
        op_type="layer_norm",
        name="ln_f",
        input_names=[prev_output],
        output_names=["final_normed"],
        weight_names=["transformer.ln_f.weight", "transformer.ln_f.bias"],
        shapes={"input": (max_seq_len, n_embd)},
        attrs={"d_model": n_embd, "eps": 1e-5},
    ))

    # 6. LM head (tied to wte.weight typically)
    ops.append(Op(
        op_type="sparse_linear",
        name="lm_head",
        input_names=["final_normed"],
        output_names=["logits"],
        weight_names=["lm_head.weight"],
        shapes={
            "input": (max_seq_len, n_embd),
            "output": (max_seq_len, vocab_size),
            "weight": (vocab_size, n_embd),
        },
        attrs={
            "in_features": n_embd,
            "out_features": vocab_size,
            "has_bias": False,
            "seq_len": max_seq_len,
            "batch_matmul": True,
        },
    ))

    return TracedModel(
        arch="gpt2",
        ops=ops,
        input_shape=(max_seq_len,),  # token IDs
        output_shape=(max_seq_len, vocab_size),
        metadata={
            "n_layer": n_layer,
            "n_head": n_head,
            "n_embd": n_embd,
            "vocab_size": vocab_size,
            "max_seq_len": max_seq_len,
            "head_dim": head_dim,
        },
    )
