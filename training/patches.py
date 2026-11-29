"""Speed patches for Qwen3.5 in transformers.

transformers falls back to a PyTorch depthwise conv when the `causal_conv1d` CUDA package is
missing. That fallback also upcasts to the fp32 weight dtype. flash-linear-attention ships a
fused Triton causal conv (with backward) that we use instead.
"""

import torch


def apply_fast_kernels() -> bool:
    try:
        from fla.modules.causal_conv1d import causal_conv1d as fla_causal_conv1d
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    except ImportError:
        return False

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        x = hidden_states.transpose(1, 2)  # [B, D, T] -> [B, T, D]
        w = weight.to(x.dtype)
        b = bias.to(x.dtype) if bias is not None else None
        out, _ = fla_causal_conv1d(x, weight=w, bias=b, activation=activation)
        return out.transpose(1, 2)

    m.causal_conv1d_fn = causal_conv1d_fn
    return True
