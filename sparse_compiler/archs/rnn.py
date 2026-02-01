"""
RNN architecture tracer.

Traces: input -> rnn_step (loop over timesteps) -> output_linear
Supports MicroRNN_MC and similar nn.RNN-based models.
"""

import torch
import torch.nn as nn
from sparse_compiler.trace import Op, TracedModel


def trace_rnn(model: nn.Module, sample_input=None, **kwargs) -> TracedModel:
    """
    Trace an RNN model.

    Expected model structure:
        model.rnn: nn.RNN (1 layer)
        model.output: nn.Linear

    Args:
        model: RNN model
        sample_input: optional, shape (batch, seq_len, input_dim)
    """
    sd = model.state_dict()

    # Find the RNN module
    rnn_mod = None
    rnn_prefix = None
    output_mod = None
    output_prefix = None

    for name, mod in model.named_modules():
        if isinstance(mod, nn.RNN):
            rnn_mod = mod
            rnn_prefix = name
        elif isinstance(mod, nn.Linear):
            output_mod = mod
            output_prefix = name

    if rnn_mod is None:
        raise ValueError("Could not find nn.RNN in model")
    if output_mod is None:
        raise ValueError("Could not find output nn.Linear in model")

    input_size = rnn_mod.input_size
    hidden_size = rnn_mod.hidden_size
    output_size = output_mod.out_features
    has_bias = rnn_mod.bias
    nonlinearity = rnn_mod.nonlinearity  # "tanh" or "relu"

    # Determine seq_len from sample_input or kwargs
    seq_len = kwargs.get("seq_len", None)
    if seq_len is None and sample_input is not None:
        seq_len = sample_input.shape[1] if sample_input.dim() == 3 else sample_input.shape[0]
    if seq_len is None:
        seq_len = 100  # default

    # Build ops
    ops = []

    # RNN step
    weight_names = [
        f"{rnn_prefix}.weight_ih_l0",
        f"{rnn_prefix}.weight_hh_l0",
    ]
    if has_bias:
        weight_names.extend([
            f"{rnn_prefix}.bias_ih_l0",
            f"{rnn_prefix}.bias_hh_l0",
        ])

    rnn_op = Op(
        op_type="rnn_step",
        name="rnn",
        input_names=["input"],
        output_names=["hidden"],
        weight_names=weight_names,
        shapes={
            "input": (seq_len, input_size),
            "hidden": (hidden_size,),
            "weight_ih": (hidden_size, input_size),
            "weight_hh": (hidden_size, hidden_size),
        },
        attrs={
            "nonlinearity": nonlinearity,
            "seq_len": seq_len,
            "input_size": input_size,
            "hidden_size": hidden_size,
            "has_bias": has_bias,
        },
    )
    ops.append(rnn_op)

    # Output linear
    out_weight_names = [f"{output_prefix}.weight"]
    if output_mod.bias is not None:
        out_weight_names.append(f"{output_prefix}.bias")

    output_op = Op(
        op_type="sparse_linear",
        name="output",
        input_names=["hidden"],
        output_names=["logits"],
        weight_names=out_weight_names,
        shapes={
            "input": (hidden_size,),
            "output": (output_size,),
            "weight": (output_size, hidden_size),
        },
        attrs={
            "in_features": hidden_size,
            "out_features": output_size,
            "has_bias": output_mod.bias is not None,
        },
    )
    ops.append(output_op)

    return TracedModel(
        arch="rnn",
        ops=ops,
        input_shape=(seq_len, input_size),
        output_shape=(output_size,),
        metadata={
            "seq_len": seq_len,
            "input_size": input_size,
            "hidden_size": hidden_size,
            "output_size": output_size,
            "nonlinearity": nonlinearity,
        },
    )
