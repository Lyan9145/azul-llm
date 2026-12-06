"""Supervised fine-tuning on teacher moves (loss on the move completion only).

python -m training.sft.train_sft --model base_model --train ~/data/azul-llm/sft/train.jsonl.gz \
    --val ~/data/azul-llm/sft/val.jsonl.gz --out ~/data/azul-llm/ckpt/sft --epochs 2
"""

import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.common import (CompletionTable, bucket_batches, collate, cosine_lr, load_examples,
                             save_checkpoint, trainable_param_groups)
from training.patches import apply_fast_kernels


@torch.no_grad()
def evaluate(model, tok, val, pad_id, device, max_tokens, n_decode=1000, decode_batch=64):
    """Teacher-forced loss / token acc / move acc, plus greedy raw decoding legality on a sample."""
    from agents.llm import LLMPlayer

    model.eval()
    tot_loss = tot_tok = tot_correct = moves = move_correct = 0
    for b in bucket_batches(val, max_tokens, 512, shuffle=False):
        exs = [val[i] for i in b]
        ids, att, rows, cols, tgts = collate(exs, pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            logits = model.lm_head(h[rows, cols]).float()
        tot_loss += F.cross_entropy(logits, tgts, reduction="sum").item()
        ok = (logits.argmax(-1) == tgts)
        tot_tok += len(tgts)
        tot_correct += ok.sum().item()
        per_move = torch.zeros(len(exs), device=device).index_add_(0, rows, (~ok).float())
        moves += len(exs)
        move_correct += (per_move == 0).sum().item()
    sample = random.Random(0).sample(range(len(val)), min(n_decode, len(val)))
    player = LLMPlayer(model, tok, mode="raw", max_batch=decode_batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dec = player.decide_ids([val[i].prompt for i in sample], [val[i].legal for i in sample])
    legal = sum(d.action is not None and d.action in val[i].legal for d, i in zip(dec, sample))
    agree = sum(d.action == val[i].action for d, i in zip(dec, sample))
    tie = sum(d.action in (val[i].best or [val[i].action]) for d, i in zip(dec, sample))
    model.train()
    torch.cuda.empty_cache()
    return {"val_loss": tot_loss / tot_tok, "val_tok_acc": tot_correct / tot_tok,
            "val_move_acc": move_correct / moves, "decode_legal": legal / len(sample),
            "decode_agree": agree / len(sample), "decode_best": tie / len(sample)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True, nargs="+", help="path or path:max_examples")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch_seqs", type=int, default=128, help="sequences per optimizer step")
    ap.add_argument("--micro_tokens", type=int, default=16384, help="padded tokens per micro-batch")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--freeze_embed", action="store_true")
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--max_train", type=int, default=0, help="subsample training set (0 = all)")
    ap.add_argument("--n_decode", type=int, default=1000)
    ap.add_argument("--save_epochs", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--legal_list", action="store_true", help="append the legal-move block to prompts")
    ap.add_argument("--use_weights", action="store_true",
                    help="weight each example's loss by its record 'weight' (soft targets: one record per candidate)")
    ap.add_argument("--mem_frac", type=float, default=0.0, help="cap CUDA memory to this fraction (shared GPUs)")
    args = ap.parse_args()

    apply_fast_kernels()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    tok = AutoTokenizer.from_pretrained(args.model)
    table = CompletionTable(tok)
    t0 = time.time()
    train = []
    for spec in args.train:  # "path" or "path:max_examples" (random subsample of that file)
        path, _, n = spec.partition(":")
        exs = load_examples(os.path.expanduser(path), tok, table, legal_list=args.legal_list)
        if n:
            exs = random.Random(args.seed).sample(exs, min(int(n), len(exs)))
        print(f"  {path}: {len(exs)} examples", flush=True)
        train += exs
    if args.max_train:
        train = random.Random(args.seed).sample(train, args.max_train)
    val = load_examples(args.val, tok, table, legal_list=args.legal_list)
    print(f"train {len(train)} val {len(val)} examples, tokenised in {time.time() - t0:.0f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(trainable_param_groups(model, args.freeze_embed, args.weight_decay),
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    pad_id = tok.pad_token_id

    # weighted loss is normalised by the mean weight, so the effective step size matches unweighted SFT
    w_norm = sum(e.weight for e in train) / len(train) if args.use_weights else 1.0
    steps_per_epoch = len(train) // args.batch_seqs
    total_steps = int(steps_per_epoch * args.epochs)
    print(f"{total_steps} optimizer steps ({steps_per_epoch}/epoch)", flush=True)
    step, epoch, seen_tokens = 0, 0, 0
    metrics = evaluate(model, tok, val, pad_id, device, args.micro_tokens, args.n_decode)
    print("init", json.dumps(metrics), flush=True)
    log.write(json.dumps({"step": 0, **metrics}) + "\n"); log.flush()
    t_start = time.time()
    while step < total_steps:
        # group micro-batches into optimizer steps of ~batch_seqs sequences
        micro = bucket_batches(train, args.micro_tokens, args.batch_seqs, shuffle=True, seed=args.seed + epoch)
        acc_seqs, acc_loss, acc_tok = 0, 0.0, 0
        for mb in micro:
            exs = [train[i] for i in mb]
            ids, att, rows, cols, tgts = collate(exs, pad_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
                logits = model.lm_head(h[rows, cols]).float()
            # mean over tokens of the optimizer step: scale by tokens / expected tokens per step
            ce = F.cross_entropy(logits, tgts, reduction="none")
            if args.use_weights:
                w = torch.tensor([e.weight for e in exs], device=device)[rows] / w_norm
                (ce * w).sum().div(args.batch_seqs * 5.0).backward()
            else:
                ce.sum().div(args.batch_seqs * 5.0).backward()
            loss_sum = ce.detach().sum()
            acc_seqs += len(exs)
            acc_loss += loss_sum.item()
            acc_tok += len(tgts)
            seen_tokens += int(att.sum())
            if acc_seqs < args.batch_seqs:
                continue
            lr = cosine_lr(step, total_steps, args.warmup, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                el = time.time() - t_start
                rec = {"step": step, "epoch": epoch, "loss": acc_loss / acc_tok, "lr": lr, "gnorm": gnorm,
                       "tok_per_s": seen_tokens / el, "elapsed": el}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
            acc_seqs, acc_loss, acc_tok = 0, 0.0, 0
            if step % args.eval_every == 0 or step == total_steps:
                metrics = evaluate(model, tok, val, pad_id, device, args.micro_tokens, args.n_decode)
                print("eval", step, json.dumps(metrics), flush=True)
                log.write(json.dumps({"step": step, **metrics}) + "\n"); log.flush()
            if step >= total_steps:
                break
        epoch += 1
        if args.save_epochs and step < total_steps:
            save_checkpoint(model, tok, os.path.join(args.out, f"epoch{epoch}"))
    save_checkpoint(model, tok, args.out)
    print(f"saved {args.out} after {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
