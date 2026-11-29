"""Probe: load base model text-only, tokenizer stats, padding invariance, throughput."""
import sys, time
from random import Random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from azul_env import AzulEnv
from azul_env.text import render_prompt, completion_text, all_move_strings

path = sys.argv[1]
dev = "cuda"
tok = AutoTokenizer.from_pretrained(path)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
print(type(model).__name__, "loaded in", round(time.time() - t0, 1), "s; params", sum(p.numel() for p in model.parameters()) / 1e6, "M")
print("conv bias:", model.model.layers[0].linear_attn.conv1d.bias is not None)

# prompts from random games
env = AzulEnv(); rng = Random(0); prompts = []
for seed in range(30):
    turn = env.reset(seed)
    while not turn["terminated"]:
        prompts.append(render_prompt(turn["observation"], turn["current_player"]))
        turn = env.step(rng.choice(turn["legal_action_ids"]))
lens = [len(tok(p).input_ids) for p in prompts]
print("prompts", len(prompts), "tokens min/mean/max", min(lens), sum(lens) / len(lens), max(lens))
print(prompts[5]); print(repr(tok.convert_ids_to_tokens(tok(prompts[5]).input_ids)[:60]))

# completion tokenization and joint-vs-separate consistency
moves = all_move_strings()
comp = [tok(completion_text(a)).input_ids for a in range(180)]
print("completion token lengths", sorted(set(len(c) for c in comp)), tok.convert_ids_to_tokens(comp[31]), tok.convert_ids_to_tokens(comp[5]))
bad = 0
for a in range(180):
    joint = tok(prompts[0] + completion_text(a)).input_ids
    sep = tok(prompts[0]).input_ids + comp[a]
    bad += joint != sep
print("joint!=separate tokenizations:", bad)
vocab_moves = sorted(set(t for c in comp for t in c))
print("distinct move tokens", len(vocab_moves))

# padding invariance: logprob of completion tokens
def seq_logprobs(ids_list, comp_list, pad_side):
    seqs = [p + c for p, c in zip(ids_list, comp_list)]
    T = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    inp = torch.full((len(seqs), T), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        if pad_side == "left":
            inp[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
        else:
            inp[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    pos = (att.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        out = model(input_ids=inp.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev)).logits.float()
    lps = []
    for i, (p, c) in enumerate(zip(ids_list, comp_list)):
        s = len(p) + len(c)
        off = T - s if pad_side == "left" else 0
        lp = torch.log_softmax(out[i, off + len(p) - 1: off + s - 1], -1)
        lps.append(lp.gather(1, torch.tensor(c, device=dev)[:, None]).sum().item())
    return lps

idx = [0, 7, 33, 120, 250, 400, 555, 701]
P = [tok(prompts[i]).input_ids for i in idx]
C = [comp[(i * 37) % 180] for i in idx]
single = [seq_logprobs([p], [c], "right")[0] for p, c in zip(P, C)]
left = seq_logprobs(P, C, "left"); right = seq_logprobs(P, C, "right")
print("single", [round(x, 3) for x in single])
print("left  max|diff|", max(abs(a - b) for a, b in zip(single, left)))
print("right max|diff|", max(abs(a - b) for a, b in zip(single, right)))

# throughput: prefill of B prompts
for B in (64, 256):
    ids = [tok(prompts[i % len(prompts)]).input_ids for i in range(B)]
    T = max(map(len, ids))
    inp = torch.full((B, T), tok.pad_token_id); att = torch.zeros((B, T), dtype=torch.long)
    for i, s in enumerate(ids):
        inp[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
    inp, att = inp.to(dev), att.to(dev)
    with torch.no_grad():
        for rep in range(3):
            torch.cuda.synchronize(); t = time.time()
            model.model(input_ids=inp, attention_mask=att)
            torch.cuda.synchronize()
    dt = time.time() - t
    print(f"prefill B={B} T={T}: {dt * 1000:.0f} ms, {B * T / dt / 1000:.0f}k tok/s, mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
