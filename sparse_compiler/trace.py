"""
Model tracer: build an ordered list of operations from a PyTorch model.

Rather than attempting a general-purpose torch.fx-style trace, we use
architecture-specific trace functions that describe the computation graph
manually. This is simple, correct, and sufficient for our target architectures.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


@dataclass
class Op:
    """A single operation in the computation graph."""
    op_type: str  # sparse_linear, rnn_step, attention, layer_norm, gelu, relu, residual_add, embedding, softmax
    name: str  # unique name for this op
    input_names: List[str] = field(default_factory=list)
    output_names: List[str] = field(default_factory=list)
    weight_names: List[str] = field(default_factory=list)  # keys in state_dict
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    attrs: Dict[str, Any] = field(default_factory=dict)  # extra attributes (e.g. activation type)


@dataclass
class TracedModel:
    """Complete traced computation graph."""
    arch: str  # "rnn", "transformer", "gpt2"
    ops: List[Op] = field(default_factory=list)
    input_shape: Tuple[int, ...] = ()  # e.g. (seq_len, n_features)
    output_shape: Tuple[int, ...] = ()  # e.g. (n_classes,)
    metadata: Dict[str, Any] = field(default_factory=dict)


def trace_model(model, arch: str, sample_input=None, **kwargs) -> TracedModel:
    """
    Trace a model to produce an ordered list of operations.

    Args:
        model: PyTorch nn.Module (with loaded weights)
        arch: one of "rnn", "transformer", "gpt2"
        sample_input: optional sample input tensor for shape inference
        **kwargs: architecture-specific arguments

    Returns:
        TracedModel with ops in execution order
    """
    if arch == "rnn":
        from sparse_compiler.archs.rnn import trace_rnn
        return trace_rnn(model, sample_input=sample_input, **kwargs)
    elif arch == "transformer":
        from sparse_compiler.archs.transformer import trace_transformer
        return trace_transformer(model, sample_input=sample_input, **kwargs)
    elif arch == "gpt2":
        from sparse_compiler.archs.gpt2 import trace_gpt2
        return trace_gpt2(model, sample_input=sample_input, **kwargs)
    else:
        raise ValueError(f"Unknown architecture: {arch}. Supported: rnn, transformer, gpt2")
