"""Batched LLM Azul player with raw or legal-move-constrained decoding.

The model reads `render_prompt(obs, seat)` (optionally after a fixed prefix, e.g. rules and
few-shot examples) and writes a move completion such as " F3 yellow 2\\n".

  mode="raw":          full-vocabulary decoding; the text is parsed and may be illegal.
  mode="constrained":  at every step only tokens that continue some legal move are allowed
                       (a trie over the tokenised legal completions), so the move is always legal.

Decoding uses one left-padded prefill plus cached single-token steps. In transformers>=5.15 the
Gated DeltaNet layers zero padded positions; scripts/probe_model.py checks that the log-probs
match unpadded runs (fp32 max |diff| 4e-3).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from azul_env.text import completion_text, parse_move, render_prompt

N_ACTIONS = 180


@dataclass
class Decision:
    action: int | None      # parsed action (None if unparsable)
    text: str               # raw completion text
    tokens: list[int]       # completion token ids
    logprob: float          # log-prob of `tokens` under the sampling distribution


def load_model(path: str, device: str = "cuda", dtype=torch.bfloat16):
    from training.patches import apply_fast_kernels

    apply_fast_kernels()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return model, tok


class LLMPlayer:
    def __init__(self, model, tok, mode: str = "raw", temperature: float = 0.0, prefix: str = "",
                 max_batch: int = 256, max_new_tokens: int = 8, seed: int = 0, name: str = "llm",
                 max_tokens: int = 65536, legal_list: bool = False):
        assert mode in ("raw", "constrained")
        self.model, self.tok = model, tok
        self.mode, self.temperature = mode, temperature
        self.prefix_ids = tok(prefix).input_ids if prefix else []
        self.max_batch, self.max_new_tokens, self.max_tokens = max_batch, max_new_tokens, max_tokens
        self.name = name
        self.legal_list = legal_list
        self.device = next(model.parameters()).device
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.comp_ids = [tok(completion_text(a)).input_ids for a in range(N_ACTIONS)]
        self.newline_ids = set()
        if mode == "raw":
            vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
            self.newline_ids = {i for i, t in enumerate(vocab) if t is not None and "Ċ" in t}
        self.eos_ids = {tok.eos_token_id, tok.pad_token_id}
        move_tokens = sorted({t for c in self.comp_ids for t in c})
        self.move_tokens = torch.tensor(move_tokens, device=self.device)
        self.move_index = {t: i for i, t in enumerate(move_tokens)}
        self.lm_weight = model.get_output_embeddings().weight

    # ------------------------------------------------------------------ public API
    def prompt_ids(self, turn) -> list[int]:
        legal = turn["legal_action_ids"] if self.legal_list else None
        return self.prefix_ids + self.tok(render_prompt(turn["observation"], turn["current_player"], legal)).input_ids

    def act_batch(self, turns) -> list[tuple[int | None, str]]:
        return [(d.action, d.text) for d in self.decide(turns)]

    def decide(self, turns) -> list[Decision]:
        prompts = [self.prompt_ids(t) for t in turns]
        return self.decide_ids(prompts, [t["legal_action_ids"] for t in turns])

    def decide_text(self, prompt_texts: list[str], legal: list[list[int]]) -> list[Decision]:
        prompts = [self.prefix_ids + ids for ids in self.tok(prompt_texts).input_ids]
        return self.decide_ids(prompts, legal)

    def decide_ids(self, prompts: list[list[int]], legal: list[list[int]]) -> list[Decision]:
        out: list[Decision] = []
        longest = max(map(len, prompts), default=1)
        cap = max(1, min(self.max_batch, self.max_tokens // longest))
        # equal-sized chunks (same chunk count as filling each to `cap`): lower peak memory, same speed
        n_chunks = max(1, -(-len(prompts) // cap))
        chunk = max(1, -(-len(prompts) // n_chunks))
        for i in range(0, len(prompts), chunk):
            out += self._decide_chunk(prompts[i:i + chunk], legal[i:i + chunk])
        return out

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def _decide_chunk(self, prompts: list[list[int]], legal: list[list[int]]) -> list[Decision]:
        B, T = len(prompts), max(map(len, prompts))
        pad = self.tok.pad_token_id
        ids = torch.full((B, T), pad, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, T - len(p):] = torch.tensor(p)
            att[i, T - len(p):] = 1
        ids, att = ids.to(self.device), att.to(self.device)
        pos = (att.cumsum(1) - 1).clamp(min=0)
        cache = DynamicCache(config=self.model.config)
        h = self.model.model(input_ids=ids, attention_mask=att, position_ids=pos,
                             past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        last_pos = pos[:, -1]

        if self.mode == "constrained":
            cands = [[(a, self.comp_ids[a]) for a in lg] for lg in legal]
        tokens = [[] for _ in range(B)]
        logp = torch.zeros(B, device=self.device)
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        for step in range(self.max_new_tokens):
            if self.mode == "constrained":
                logits = (h @ self.lm_weight[self.move_tokens].T).float()
                mask = torch.full(logits.shape, float("-inf"))
                done_cpu = done.tolist()
                for i in range(B):
                    if done_cpu[i]:
                        mask[i, 0] = 0.0
                    else:
                        for t in {c[step] for _, c in cands[i]}:
                            mask[i, self.move_index[t]] = 0.0
                logits = logits + mask.to(self.device, non_blocking=True)
            else:
                logits = (h @ self.lm_weight.T).float()
            lp = torch.log_softmax(logits / max(self.temperature, 1e-6) if self.temperature > 0 else logits, -1)
            if self.temperature > 0:
                choice = torch.multinomial(lp.exp(), 1, generator=self.gen).squeeze(1)
            else:
                choice = lp.argmax(-1)
            chosen_lp = lp.gather(1, choice[:, None]).squeeze(1)
            logp = logp + torch.where(done, torch.zeros_like(chosen_lp), chosen_lp)
            if self.mode == "constrained":
                tok_ids = self.move_tokens[choice]
            else:
                tok_ids = choice
            tok_list = tok_ids.tolist()
            done_cpu = done.tolist()
            for i in range(B):
                if done_cpu[i]:
                    continue
                t = tok_list[i]
                tokens[i].append(t)
                if self.mode == "constrained":
                    cands[i] = [(a, c) for a, c in cands[i] if c[step] == t]
                    if len(cands[i][0][1]) == step + 1:
                        done[i] = True
                elif t in self.newline_ids or t in self.eos_ids:
                    done[i] = True
            if bool(done.all()) or step == self.max_new_tokens - 1:
                break
            att = torch.cat([att, torch.ones((B, 1), dtype=att.dtype, device=self.device)], 1)
            last_pos = last_pos + 1
            h = self.model.model(input_ids=tok_ids[:, None], attention_mask=att, position_ids=last_pos[:, None],
                                 past_key_values=cache, use_cache=True).last_hidden_state[:, -1]

        out = []
        lps = logp.tolist()
        for i in range(B):
            text = self.tok.decode(tokens[i])
            if self.mode == "constrained":
                action = cands[i][0][0] if len(cands[i]) == 1 and len(cands[i][0][1]) == len(tokens[i]) else None
            else:
                action = parse_move(text)
            out.append(Decision(action, text, tokens[i], lps[i]))
        return out
