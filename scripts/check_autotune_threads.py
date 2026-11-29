"""Stress test: two threads run fla's chunked gated-delta-rule fwd+bwd with ever-new batch sizes
(each one a new autotune key), as the async RL sampler and trainer threads do.

  TRITON_CACHE_DIR=<fresh dir> python scripts/check_autotune_threads.py [--patch]

Without --patch this can fail with "TypeError: 'NoneType' object is not a mapping"."""
import sys
import threading
import traceback

import torch

if "--patch" in sys.argv:
    from training.patches import make_triton_autotune_threadsafe
    print("patched classes:", make_triton_autotune_threadsafe())
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

errors = []


def worker(offset, T, iters=40):
    try:
        for i in range(iters):
            B = 1 + (offset + 2 * i) % 79  # new batch size -> new autotune key
            q, k = (torch.randn(B, T, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
            v = torch.randn(B, T, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            g = torch.nn.functional.logsigmoid(torch.randn(B, T, 4, device="cuda", dtype=torch.float32)).requires_grad_()
            beta = torch.rand(B, T, 4, device="cuda", dtype=torch.bfloat16).requires_grad_()
            o, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
            o.float().sum().backward()
    except Exception:
        errors.append(traceback.format_exc(limit=2))


threads = [threading.Thread(target=worker, args=(0, 300)), threading.Thread(target=worker, args=(1, 317))]
[t.start() for t in threads]
[t.join() for t in threads]
print("errors:", len(errors))
for e in errors:
    print(e.strip().splitlines()[-1])
