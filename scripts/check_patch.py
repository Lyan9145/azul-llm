"""Check the speed patches (training/patches.py) against the eager reference path.

1. fla causal conv: logits and cached decoding must match the reference path.
2. fla fused RMSNorms: completion token log-probs in strict fp32 (TF32 off), compared with the
   noise floor of an algebraically identical rewrite of the eager norm (x / sqrt instead of
   x * rsqrt); fla's GDN kernels use TF32 dots internally, so fp32 is not bit-stable.
usage: PYTHONPATH=. python scripts/check_patch.py [model_dir]
"""
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from azul_env import AzulEnv
from azul_env.text import completion_text, render_prompt

path = sys.argv[1] if len(sys.argv) > 1 else "base_model"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
env = AzulEnv(); turn = env.reset(3)
ids = torch.tensor([tok(render_prompt(turn["observation"], 0) + " F1 blue 2\n").input_ids], device="cuda")
from training import patches
with torch.no_grad():
    ref = model(input_ids=ids).logits.float()
    patches.apply_fast_kernels(fused_norms=False)
    new = model(input_ids=ids).logits.float()
print("conv patch: max |logit diff| fp32:", (ref - new).abs().max().item())

# fused norms: token log-probs of random legal completions on states from greedy/random play
from training.common import MoveExample, collate, completion_logprobs
from agents.classical import make_agent
from transformers.models.qwen3_5 import modeling_qwen3_5 as m

g, rng, turns = make_agent("greedy"), random.Random(0), []
for seed in range(12):
    t = env.reset(seed)
    while not t["terminated"]:
        turns.append(t)
        t = env.step(g.act(t) if rng.random() < 0.8 else rng.choice(t["legal_action_ids"]))
rng.shuffle(turns)
exs = [MoveExample(tok(render_prompt(t["observation"], t["current_player"])).input_ids,
                   tok(completion_text(rng.choice(t["legal_action_ids"]))).input_ids) for t in turns[:128]]


def token_logprobs():
    out = []
    with torch.no_grad():
        for i in range(0, len(exs), 32):
            lp, _ = completion_logprobs(model, *collate(exs[i:i + 32], tok.pad_token_id, "cuda"))
            out.append(lp)
    return torch.cat(out)


eager = token_logprobs()
patches.apply_fused_norms()
fused = token_logprobs()
patches.apply_fused_norms(enable=False)


def rewrite(self, x):
    xf = x.float()
    return (xf / torch.sqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())).type_as(x)


m.Qwen3_5RMSNorm.forward = rewrite
floor = token_logprobs()
patches.apply_fused_norms(enable=False)
d, f = (fused - eager).abs(), (floor - eager).abs()
print(f"fused norms, strict fp32: max |token lp diff| {d.max().item():.2e} (mean {d.mean().item():.1e}); "
      f"noise floor (eager rewrite): max {f.max().item():.2e} (mean {f.mean().item():.1e})")
from agents.llm import LLMPlayer
patches.apply_fused_norms()
p = LLMPlayer(model, tok, mode="constrained")
d = p.decide([turn])[0]
print("constrained decision", d.action, repr(d.text), round(d.logprob, 3))
