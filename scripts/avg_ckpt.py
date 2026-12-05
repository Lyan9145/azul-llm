"""Uniform weight average of HF checkpoints (fp32 accumulate, saved in the first checkpoint's dtype).

python scripts/avg_ckpt.py OUT CKPT1 CKPT2 [...]
"""
import glob, os, shutil, sys

import torch
from safetensors.torch import load_file, save_file

out, ckpts = sys.argv[1], sys.argv[2:]
files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(ckpts[0], "*.safetensors")))
os.makedirs(out, exist_ok=True)
for name in files:
    acc, dtypes = None, {}
    for c in ckpts:
        sd = load_file(os.path.join(c, name))
        if acc is None:
            acc = {k: v.float() for k, v in sd.items()}
            dtypes = {k: v.dtype for k, v in sd.items()}
        else:
            assert sd.keys() == acc.keys()
            for k, v in sd.items():
                acc[k] += v.float()
    save_file({k: (v / len(ckpts)).to(dtypes[k]).contiguous() for k, v in acc.items()}, os.path.join(out, name),
              metadata={"format": "pt"})
for f in os.listdir(ckpts[0]):
    if not f.endswith(".safetensors"):
        shutil.copy(os.path.join(ckpts[0], f), out)
print("averaged", len(ckpts), "->", out, files)
