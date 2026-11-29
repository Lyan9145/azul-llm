"""Evaluate an LLM checkpoint in the arena against classical opponents.

python -m evaluation.eval_llm --model base_model --modes raw,constrained --prefix fewshot \
    --opponents "random;greedy;teacher" --seeds 10000:10500 --out ~/data/azul-llm/eval/base
"""

import argparse
import json
import os
import time
from multiprocessing import get_context

from evaluation.arena import fmt, parse_seeds, play_match, save_records, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--modes", default="raw,constrained")
    ap.add_argument("--prefix", default="none", choices=["none", "rules", "fewshot"])
    ap.add_argument("--opponents", default="random;greedy;teacher")
    ap.add_argument("--seeds", default="20000:20100")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_batch", type=int, default=256)
    ap.add_argument("--legal_list", action="store_true", help="append the legal-move block to prompts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pool = get_context("fork").Pool(args.workers)  # fork before CUDA is initialised

    import torch
    from agents.llm import LLMPlayer, load_model
    from evaluation.prompts import fewshot_prefix, rules_prefix

    prefix = {"none": "", "rules": rules_prefix(), "fewshot": fewshot_prefix()}[args.prefix]
    model, tok = load_model(args.model)
    name = args.name or os.path.basename(os.path.normpath(args.model))
    seeds = parse_seeds(args.seeds)
    for mode in args.modes.split(","):
        player = LLMPlayer(model, tok, mode=mode, temperature=args.temperature, prefix=prefix,
                           max_batch=args.max_batch, name=name, legal_list=args.legal_list)
        for opp in args.opponents.split(";"):
            t = time.time()
            recs = play_match(player, opp, seeds, pool=pool, log_raw=(mode == "raw"))
            s = summarize(recs)
            tag = f"{name}[{mode},{args.prefix}{'+legal' if args.legal_list else ''},T={args.temperature}]"
            s.update(a=tag, b=opp, seconds=time.time() - t, model=args.model, mode=mode,
                     prefix=args.prefix, temperature=args.temperature, seeds=args.seeds)
            print(fmt(tag, opp, s), f" {s['seconds']:.0f}s", flush=True)
            with open(os.path.join(args.out, "summary.jsonl"), "a") as f:
                f.write(json.dumps(s) + "\n")
            save_records(os.path.join(args.out, f"games_{mode}_{opp.replace(':', '_')}.jsonl"), recs, s)
    pool.close()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
