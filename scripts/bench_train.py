"""Benchmark SFT forward+backward throughput for several configurations."""
import sys, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM

cfg = sys.argv[1]  # e.g. "ckpt=1,tokens=8192,patch=1"
kv = dict(x.split("=") for x in cfg.split(","))
if kv.get("patch") == "1":
    from training.patches import apply_fast_kernels
    print("patched", apply_fast_kernels())
model = AutoModelForCausalLM.from_pretrained("base_model", dtype=torch.float32).cuda()
if kv.get("ckpt") == "1":
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
T = 290
B = int(kv["tokens"]) // T
ids = torch.randint(1000, 50000, (B, T), device="cuda")
att = torch.ones_like(ids)
rows = torch.arange(B, device="cuda").repeat_interleave(5)
cols = torch.tensor([T - 6 + j for j in range(5)] * B, device="cuda")
tg = torch.randint(1000, 50000, (B * 5,), device="cuda")
for it in range(8):
    if it == 3:
        torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        loss = F.cross_entropy(model.lm_head(h[rows, cols]).float(), tg)
    loss.backward()
    if it % 2 == 1:
        opt.step(); opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()
dt = (time.time() - t) / 5
print(f"{cfg}: B={B} {B * T / dt:.0f} tok/s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
