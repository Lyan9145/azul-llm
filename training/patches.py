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
