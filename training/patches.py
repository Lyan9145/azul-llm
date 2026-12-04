"""Speed patches for Qwen3.5 in transformers.

transformers falls back to a PyTorch depthwise conv when the `causal_conv1d` CUDA package is
missing. That fallback also upcasts to the fp32 weight dtype. flash-linear-attention ships a
fused Triton causal conv (with backward) that we use instead.

The eager RMSNorms (zero-centred `Qwen3_5RMSNorm`, and the gated norm in the Gated DeltaNet
layers) run ~6-10 separate elementwise kernels with fp32 intermediates; together with the other
elementwise ops they took ~40% of the training step's GPU time. fla's fused Triton norms (with
backward) compute the same function in fp32 in one kernel: training +15%, sampling prefill +18%
(RTX 4090, rl2 checkpoint). Equivalence (scripts/check_patch.py): in strict fp32 the max |token
log-prob diff| vs the eager norms is 1e-2 (mean 5e-4), the same as an algebraically identical
rewrite of the eager norm (x / sqrt instead of x * rsqrt), i.e. the model's fp32 noise floor
(fla's GDN kernels use TF32 dots); gradients agree to cosine 0.9997 (median over tensors) under
bf16 autocast; the bf16 sampler's log-probs move closer to the fp32 reference (mean |diff| 0.0063
vs 0.0078).

transformers also warns that `causal_conv1d_update` (single-token cached decoding) falls back to
PyTorch. That is harmless here: fla's update kernel was not faster (decode steps are ~18% of
sampling time; the prefill dominates), so it is left as is.
"""

import torch


def apply_fast_kernels(fused_norms: bool = True) -> bool:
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
    if fused_norms:
        apply_fused_norms()
    return True


_EAGER_NORMS: tuple = ()


def apply_fused_norms(enable: bool = True) -> bool:
    """Swap Qwen3.5's eager RMSNorm forwards for fla's fused Triton kernels (enable=False restores)."""
    global _EAGER_NORMS
    try:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        from fla.modules.norm.layernorm import rms_norm
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    except ImportError:
        return False
    if not _EAGER_NORMS:
        _EAGER_NORMS = (m.Qwen3_5RMSNorm.forward, m.Qwen3_5RMSNormGated.forward)
    if not enable:
        m.Qwen3_5RMSNorm.forward, m.Qwen3_5RMSNormGated.forward = _EAGER_NORMS
        return True

    eager_rmsnorm = _EAGER_NORMS[0]

    def rmsnorm_forward(self, x):
        # fla's kernel for feature dims <= 512 takes NB = cdiv(rows, 2048) as a constexpr autotune key,
        # so every new row count recompiles and re-autotunes it (hundreds of variants for the q/k norms
        # over varying prefill shapes). Those small norms stay eager; the hidden-size ones are fused.
        if x.shape[-1] <= 512:
            return eager_rmsnorm(self, x)
        # eager: (x * rsqrt(mean(x^2) + eps)) * (1 + w), in fp32, cast back to x.dtype
        return rms_norm(x, 1.0 + self.weight.float(), None, eps=self.eps)

    def gated_rmsnorm_forward(self, hidden_states, gate):
        # eager: weight * rmsnorm(x) * silu(gate) (norm before gate), cast back to x.dtype
        return rms_norm_gated(hidden_states, gate, self.weight, None, activation="swish", eps=self.variance_epsilon)

    m.Qwen3_5RMSNorm.forward = rmsnorm_forward
    m.Qwen3_5RMSNormGated.forward = gated_rmsnorm_forward
    return True


def make_triton_autotune_threadsafe() -> int:
    """Serialise Triton autotuner `run` calls across threads.

    `Autotuner.run` keeps per-call state on the shared kernel object: it sets `self.nargs` on entry
    and clears it on exit. With async RL rollouts, the sampler thread and the trainer thread run
    the same fla kernels. A benchmark in one thread then reads `self.nargs` after the other thread
    has reset it, raising "TypeError: 'NoneType' object is not a mapping" in `_bench`.

    The lock is re-entrant because fla's CachedAutotuner.run calls super().run(). Holding it costs
    microseconds per launch. It only blocks the other thread while a kernel is being benchmarked.
    Returns the number of classes patched."""
    import functools
    import threading

    from triton.runtime import autotuner as triton_autotuner

    classes = [triton_autotuner.Autotuner]
    try:
        from fla.ops.utils.cache import CachedAutotuner
        classes.append(CachedAutotuner)
    except ImportError:
        pass
    lock = threading.RLock()
    patched = 0
    for cls in classes:
        run = cls.__dict__.get("run")
        if run is None or getattr(run, "_threadsafe", False):
            continue

        def locked(self, *args, _run=run, **kwargs):
            with lock:
                return _run(self, *args, **kwargs)

        functools.update_wrapper(locked, run)
        locked._threadsafe = True
        cls.run = locked
        patched += 1
    return patched
