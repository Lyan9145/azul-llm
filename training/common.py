"""Shared training utilities: tokenised move datasets, length-bucketed batches, move log-probs."""

from __future__ import annotations

import gzip
import json
import math
import os
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from azul_env.text import completion_text, with_legal


def read_jsonl_gz(path: str):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


@dataclass
class MoveExample:
    prompt: list[int]
    completion: list[int]
    legal: list[int] | None = None
    action: int | None = None
    weight: float = 1.0
    best: list[int] | None = None  # actions tied with the teacher's best value (from the top-5 list)


class CompletionTable:
    """Token ids of the 180 move completions (' F3 yellow 2\\n')."""

    def __init__(self, tok):
        self.ids = [tok(completion_text(a)).input_ids for a in range(180)]

    def __getitem__(self, action: int) -> list[int]:
        return self.ids[action]


def tokenize_records(records: list[dict], tok, table: CompletionTable, batch: int = 4096,
                     legal_list: bool = False) -> list[MoveExample]:
    out = []
    for i in range(0, len(records), batch):
        chunk = records[i:i + batch]
        texts = [with_legal(r["prompt"], r["legal"]) if legal_list else r["prompt"] for r in chunk]
        ids = tok(texts).input_ids
        for r, p in zip(chunk, ids):
            top = r.get("top")
            best = [t[1] for t in top if t[0] >= top[0][0] - 1e-6] if top else None
            out.append(MoveExample(p, table[r["action"]], r.get("legal"), r["action"], r.get("weight", 1.0), best))
    return out


def load_examples(path: str, tok, table: CompletionTable, cache: bool = True,
                  legal_list: bool = False) -> list[MoveExample]:
    """Load + tokenise a gzip JSONL of {prompt, action, legal}; caches a .pt next to the file.
    legal_list=True appends the legal-move block to every prompt (prompt-format ablation)."""
    cache_path = path + (".legal" if legal_list else "") + ".tok.pt"
    if cache and os.path.exists(cache_path) and os.path.getmtime(cache_path) > os.path.getmtime(path):
        return torch.load(cache_path, weights_only=False)
    examples = tokenize_records(list(read_jsonl_gz(path)), tok, table, legal_list=legal_list)
    if cache:
        torch.save(examples, cache_path)
    return examples


def bucket_batches(examples: list, max_tokens: int, max_seqs: int, shuffle: bool = True,
                   seed: int = 0) -> list[list[int]]:
    """Index batches of similar total length, each with <= max_tokens padded tokens."""
    rng = random.Random(seed)
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    # sort within large windows so batches are length-homogeneous but still random overall
    window = max_seqs * 64
    batches = []
    for w in range(0, len(order), window):
        chunk = sorted(order[w:w + window], key=lambda i: len(examples[i].prompt) + len(examples[i].completion))
        cur, cur_max = [], 0
        for i in chunk:
            L = len(examples[i].prompt) + len(examples[i].completion)
            if cur and (max(cur_max, L) * (len(cur) + 1) > max_tokens or len(cur) >= max_seqs):
                batches.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, L)
        if cur:
            batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(examples: list[MoveExample], pad_id: int, device):
    """Right-padded input ids plus flat (row, position, target) indices for the completion tokens.

    Right padding is safe for training: pads come after the real tokens, so they cannot affect
    them through causal attention or the Gated DeltaNet recurrence."""
    seqs = [e.prompt + e.completion for e in examples]
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    rows, cols, tgts = [], [], []
    for i, (e, s) in enumerate(zip(examples, seqs)):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        P = len(e.prompt)
        for j, t in enumerate(e.completion):
            rows.append(i)
            cols.append(P - 1 + j)  # hidden state that predicts token j of the completion
            tgts.append(t)
    as_t = lambda x: torch.tensor(x, dtype=torch.long)
    return (ids.to(device, non_blocking=True), att.to(device, non_blocking=True),
            as_t(rows).to(device), as_t(cols).to(device), as_t(tgts).to(device))


def completion_logprobs(model, ids, att, rows, cols, tgts):
    """Per-token log-probs of the completion tokens (only those positions hit the LM head)."""
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    logits = model.lm_head(h[rows, cols]).float()
    logp = torch.log_softmax(logits, -1)
    return logp.gather(1, tgts[:, None]).squeeze(1), logits


def cosine_lr(step: int, total: int, warmup: int, base: float, final_frac: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def save_checkpoint(model, tok, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)
    tok.save_pretrained(out_dir)


def trainable_param_groups(model, freeze_embed: bool, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if freeze_embed and ("embed_tokens" in name or "lm_head" in name):
            p.requires_grad_(False)
            continue
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "embed" in name or "norm" in name else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
