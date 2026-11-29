"""Check the fla causal-conv patch: logits and cached decoding must match the reference path."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from azul_env import AzulEnv
from azul_env.text import render_prompt

tok = AutoTokenizer.from_pretrained("base_model")
model = AutoModelForCausalLM.from_pretrained("base_model", dtype=torch.float32).cuda().eval()
env = AzulEnv(); turn = env.reset(3)
ids = torch.tensor([tok(render_prompt(turn["observation"], 0) + " F1 blue 2\n").input_ids], device="cuda")
with torch.no_grad():
    ref = model(input_ids=ids).logits.float()
    from training.patches import apply_fast_kernels
    apply_fast_kernels()
    new = model(input_ids=ids).logits.float()
print("max |logit diff| fp32:", (ref - new).abs().max().item())
from agents.llm import LLMPlayer
p = LLMPlayer(model, tok, mode="constrained")
d = p.decide([turn])[0]
print("constrained decision", d.action, repr(d.text), round(d.logprob, 3))
