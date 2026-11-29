"""DAgger data collection: label the states the *student* visits with the teacher's move.

The student (an LLM checkpoint) plays seeded games against a mix of classical opponents. Its own
decision states are replayed from the logged actions and labelled by the teacher in a process pool.

python -m training.sft.dagger --model ~/data/azul-llm/ckpt/sft --games 1200 --seed0 2000000 \
    --out ~/data/azul-llm/sft/dagger1.jsonl.gz
"""

import argparse
import gzip
import json
import time
from multiprocessing import get_context

from azul_env import AzulEnv
from azul_env.text import render_prompt

_TEACHER = {}


def _label(args):
    spec, turn = args
    if spec not in _TEACHER:
        from agents.classical import make_agent
        _TEACHER[spec] = make_agent(spec)
    scores = _TEACHER[spec].scores(turn)
    best = scores[0][0]
    return min(a for v, a in scores if v >= best - 1e-9), [[round(v, 2), a] for v, a in scores[:5]]


def student_states(recs):
    """Yield (record, ply, turn) for every state where the student (side A) moved."""
    for rec in recs:
        env = AzulEnv()
        turn = env.reset(rec.seed)
        for ply, (a, mover) in enumerate(zip(rec.actions, rec.movers)):
            if mover == rec.seat_of_a:
                yield rec, ply, turn
            turn = env.step(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", type=int, default=1200, help="seeds; each is played twice (seat swap)")
    ap.add_argument("--seed0", type=int, default=2_000_000)
    ap.add_argument("--opponents", default="greedy:0.4,teacher:0.4,random:0.2")
    ap.add_argument("--temperatures", default="0,1.0")
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--legal_list", action="store_true", help="append the legal-move block to prompts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pool = get_context("fork").Pool(args.workers)

    from agents.llm import LLMPlayer, load_model
    from evaluation.arena import play_match, summarize

    model, tok = load_model(args.model)
    opps = [(o.split(":")[0], float(o.split(":")[1])) for o in args.opponents.split(",")]
    temps = [float(t) for t in args.temperatures.split(",")]
    t0 = time.time()
    all_recs, seed = [], args.seed0
    for temp in temps:
        player = LLMPlayer(model, tok, mode="raw", temperature=temp, seed=seed, legal_list=args.legal_list)
        for opp, frac in opps:
            n = max(1, int(round(args.games * frac / len(temps))))
            seeds = list(range(seed, seed + n))
            seed += n
            recs = play_match(player, opp, seeds, pool=pool)
            s = summarize(recs)
            print(f"T={temp} vs {opp}: n={s['games']} score {s['score_a']:.1f} vs {s['score_b']:.1f} "
                  f"win {100 * s['win_a']:.1f}% illegal {100 * s['illegal_rate']:.2f}%  {time.time() - t0:.0f}s",
                  flush=True)
            all_recs += recs
    states = list(student_states(all_recs))
    labels = pool.map(_label, [(args.teacher, turn) for _, _, turn in states], chunksize=64)
    with gzip.open(args.out, "wt") as f:
        for (rec, ply, turn), (action, top) in zip(states, labels):
            seat = turn["current_player"]
            f.write(json.dumps({
                "seed": rec.seed, "ply": ply, "seat": seat, "round": turn["observation"]["round_number"],
                "prompt": render_prompt(turn["observation"], seat), "action": action,
                "legal": turn["legal_action_ids"], "behaviour": "student", "top": top,
                "student_action": rec.actions[ply],
            }, separators=(",", ":")) + "\n")
    agree = sum(rec.actions[ply] == lab[0] for (rec, ply, _), lab in zip(states, labels)) / max(1, len(states))
    print(f"wrote {len(states)} states to {args.out}; student agrees with teacher on {100 * agree:.1f}%; "
          f"{time.time() - t0:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
