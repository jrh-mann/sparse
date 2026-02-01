"""
Transformer architecture tracer.

Traces: input_proj -> pos_enc_add -> layer_norm1 -> attention -> residual_add
        -> layer_norm2 -> ffn(linear+relu+linear) -> residual_add -> output_linear

Supports MicroTransformer (1-layer, 1-head) and similar.
"""

import torch
import torch.nn as nn
from sparse_compiler.trace import Op, TracedModel


def trace_transformer(model: nn.Module, sample_input=None, **kwargs) -> TracedModel:
    """
    Trace a 1-layer Transformer model (MicroTransformer-style).

    Expected structure:
        model.input_proj: nn.Linear (n_features -> d_model)
        model.pos_enc: nn.Parameter (seq_len, d_model)
        model.transformer: nn.TransformerEncoder with 1 layer
          layer: TransformerEncoderLayer with self_attn + FFN
        model.output: nn.Linear (d_model -> n_classes)
    """
    sd = model.state_dict()

    # Extract dimensions from the model
    input_proj = None
    output_linear = None
    d_model = kwargs.get("d_model", None)
    n_features = kwargs.get("n_features", None)
    n_classes = kwargs.get("n_classes", None)
    nhead = kwargs.get("nhead", 1)
    seq_len = kwargs.get("seq_len", None)
    dim_feedforward = kwargs.get("dim_feedforward", None)

    # Try to find modules
    for name, mod in model.named_modules():
        if name == "input_proj" and isinstance(mod, nn.Linear):
            input_proj = mod
            n_features = n_features or mod.in_features
            d_model = d_model or mod.out_features
        elif name == "output" and isinstance(mod, nn.Linear):
            output_linear = mod
            n_classes = n_classes or mod.out_features
        elif isinstance(mod, nn.TransformerEncoderLayer):
            if dim_feedforward is None:
                # Get from linear1
                for sub_name, sub_mod in mod.named_modules():
                    if sub_name == "linear1" and isinstance(sub_mod, nn.Linear):
                        dim_feedforward = sub_mod.out_features
                    if sub_name == "self_attn":
                        nhead = sub_mod.num_heads

    # Infer seq_len from pos_enc
    if "pos_enc" in sd:
        seq_len = seq_len or sd["pos_enc"].shape[0]
    elif sample_input is not None:
        seq_len = sample_input.shape[1] if sample_input.dim() == 3 else sample_input.shape[0]
    else:
        seq_len = seq_len or 100

    d_model = d_model or 32
    n_features = n_features or 40
    n_classes = n_classes or 3
    dim_feedforward = dim_feedforward or 128

    has_bias = input_proj.bias is not None if input_proj else False
    head_dim = d_model // nhead

    ops = []

    # 1. Input projection: (seq_len, n_features) -> (seq_len, d_model)
    input_proj_weights = ["input_proj.weight"]
    if has_bias:
        input_proj_weights.append("input_proj.bias")

    ops.append(Op(
        op_type="sparse_linear",
        name="input_proj",
        input_names=["input"],
        output_names=["projected"],
        weight_names=input_proj_weights,
        shapes={
            "input": (seq_len, n_features),
            "output": (seq_len, d_model),
            "weight": (d_model, n_features),
        },
        attrs={
            "in_features": n_features,
            "out_features": d_model,
            "has_bias": has_bias,
            "seq_len": seq_len,
            "batch_matmul": True,  # applied to each timestep
        },
    ))

    # 2. Add positional encoding
    ops.append(Op(
        op_type="residual_add",
        name="pos_enc_add",
        input_names=["projected", "pos_enc"],
        output_names=["pos_encoded"],
        weight_names=["pos_enc"],
        shapes={
            "input": (seq_len, d_model),
            "pos_enc": (seq_len, d_model),
        },
        attrs={"is_pos_enc": True},
    ))

    # 3. TransformerEncoderLayer — norm-first or norm-last?
    # PyTorch default TransformerEncoderLayer is POST-norm:
    #   x -> self_attn(x) + x -> norm1 -> ffn(x) + x -> norm2
    # Actually: x' = norm1(attn(x) + x), x'' = norm2(ffn(x') + x')

    # Self-attention sub-block
    # 3a. Layer norm 1 (applied after attention + residual in post-norm)
    # But the standard PyTorch TransformerEncoderLayer does:
    #   src2 = self_attn(src, src, src); src = norm1(src + src2)
    #   src2 = linear2(activation(linear1(src))); src = norm2(src + src2)

    # Self-attention: Q, K, V projections + attention + output projection
    layer_prefix = "transformer.layers.0"
    attn_prefix = f"{layer_prefix}.self_attn"

    # PyTorch's MultiheadAttention stores in_proj_weight (3*d_model, d_model) and out_proj
    qkv_weight_key = f"{attn_prefix}.in_proj_weight"
    qkv_bias_key = f"{attn_prefix}.in_proj_bias"
    out_proj_weight_key = f"{attn_prefix}.out_proj.weight"
    out_proj_bias_key = f"{attn_prefix}.out_proj.bias"

    attn_weights = [qkv_weight_key, out_proj_weight_key]
    if qkv_bias_key in sd:
        attn_weights.append(qkv_bias_key)
    if out_proj_bias_key in sd:
        attn_weights.append(out_proj_bias_key)

    ops.append(Op(
        op_type="attention",
        name="self_attn",
        input_names=["pos_encoded"],
        output_names=["attn_out"],
        weight_names=attn_weights,
        shapes={
            "input": (seq_len, d_model),
            "qkv_weight": (3 * d_model, d_model),
            "out_proj_weight": (d_model, d_model),
        },
        attrs={
            "d_model": d_model,
            "nhead": nhead,
            "head_dim": head_dim,
            "seq_len": seq_len,
            "has_qkv_bias": qkv_bias_key in sd,
            "has_out_proj_bias": out_proj_bias_key in sd,
        },
    ))

    # 3b. Residual add (src + attn_out)
    ops.append(Op(
        op_type="residual_add",
        name="attn_residual",
        input_names=["pos_encoded", "attn_out"],
        output_names=["attn_residual_out"],
        shapes={"input": (seq_len, d_model)},
    ))

    # 3c. LayerNorm1
    norm1_weight_key = f"{layer_prefix}.norm1.weight"
    norm1_bias_key = f"{layer_prefix}.norm1.bias"
    norm1_weights = [norm1_weight_key]
    norm1_has_bias = norm1_bias_key in sd
    if norm1_has_bias:
        norm1_weights.append(norm1_bias_key)

    ops.append(Op(
        op_type="layer_norm",
        name="norm1",
        input_names=["attn_residual_out"],
        output_names=["normed1"],
        weight_names=norm1_weights,
        shapes={"input": (seq_len, d_model)},
        attrs={"d_model": d_model, "eps": 1e-5, "has_bias": norm1_has_bias},
    ))

    # 4. FFN sub-block
    # 4a. Linear1 (d_model -> dim_feedforward) + ReLU
    ffn1_weight_key = f"{layer_prefix}.linear1.weight"
    ffn1_bias_key = f"{layer_prefix}.linear1.bias"
    ffn1_weights = [ffn1_weight_key]
    if ffn1_bias_key in sd:
        ffn1_weights.append(ffn1_bias_key)

    ops.append(Op(
        op_type="sparse_linear",
        name="ffn_linear1",
        input_names=["normed1"],
        output_names=["ffn_hidden"],
        weight_names=ffn1_weights,
        shapes={
            "input": (seq_len, d_model),
            "output": (seq_len, dim_feedforward),
            "weight": (dim_feedforward, d_model),
        },
        attrs={
            "in_features": d_model,
            "out_features": dim_feedforward,
            "has_bias": ffn1_bias_key in sd,
            "seq_len": seq_len,
            "batch_matmul": True,
        },
    ))

    # 4b. ReLU activation
    ops.append(Op(
        op_type="relu",
        name="ffn_relu",
        input_names=["ffn_hidden"],
        output_names=["ffn_activated"],
        shapes={"input": (seq_len, dim_feedforward)},
    ))

    # 4c. Linear2 (dim_feedforward -> d_model)
    ffn2_weight_key = f"{layer_prefix}.linear2.weight"
    ffn2_bias_key = f"{layer_prefix}.linear2.bias"
    ffn2_weights = [ffn2_weight_key]
    if ffn2_bias_key in sd:
        ffn2_weights.append(ffn2_bias_key)

    ops.append(Op(
        op_type="sparse_linear",
        name="ffn_linear2",
        input_names=["ffn_activated"],
        output_names=["ffn_out"],
        weight_names=ffn2_weights,
        shapes={
            "input": (seq_len, dim_feedforward),
            "output": (seq_len, d_model),
            "weight": (d_model, dim_feedforward),
        },
        attrs={
            "in_features": dim_feedforward,
            "out_features": d_model,
            "has_bias": ffn2_bias_key in sd,
            "seq_len": seq_len,
            "batch_matmul": True,
        },
    ))

    # 4d. Residual add (normed1 + ffn_out)
    ops.append(Op(
        op_type="residual_add",
        name="ffn_residual",
        input_names=["normed1", "ffn_out"],
        output_names=["ffn_residual_out"],
        shapes={"input": (seq_len, d_model)},
    ))

    # 4e. LayerNorm2
    norm2_weight_key = f"{layer_prefix}.norm2.weight"
    norm2_bias_key = f"{layer_prefix}.norm2.bias"
    norm2_weights = [norm2_weight_key]
    norm2_has_bias = norm2_bias_key in sd
    if norm2_has_bias:
        norm2_weights.append(norm2_bias_key)

    ops.append(Op(
        op_type="layer_norm",
        name="norm2",
        input_names=["ffn_residual_out"],
        output_names=["normed2"],
        weight_names=norm2_weights,
        shapes={"input": (seq_len, d_model)},
        attrs={"d_model": d_model, "eps": 1e-5, "has_bias": norm2_has_bias},
    ))

    # 5. Take last timestep
    ops.append(Op(
        op_type="select_last",
        name="select_last",
        input_names=["normed2"],
        output_names=["last_hidden"],
        shapes={
            "input": (seq_len, d_model),
            "output": (d_model,),
        },
        attrs={"seq_len": seq_len, "d_model": d_model},
    ))

    # 6. Output linear
    out_weights = ["output.weight"]
    out_has_bias = "output.bias" in sd
    if out_has_bias:
        out_weights.append("output.bias")

    ops.append(Op(
        op_type="sparse_linear",
        name="output",
        input_names=["last_hidden"],
        output_names=["logits"],
        weight_names=out_weights,
        shapes={
            "input": (d_model,),
            "output": (n_classes,),
            "weight": (n_classes, d_model),
        },
        attrs={
            "in_features": d_model,
            "out_features": n_classes,
            "has_bias": out_has_bias,
        },
    ))

    return TracedModel(
        arch="transformer",
        ops=ops,
        input_shape=(seq_len, n_features),
        output_shape=(n_classes,),
        metadata={
            "seq_len": seq_len,
            "n_features": n_features,
            "d_model": d_model,
            "nhead": nhead,
            "head_dim": head_dim,
            "dim_feedforward": dim_feedforward,
            "n_classes": n_classes,
            "has_bias": has_bias,
        },
    )
