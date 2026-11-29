"""Generate teacher-labelled SFT positions.

Each game draws a behaviour policy per seat (teacher, teacher with eps-random moves, greedy, or
random) and plays 0-4 random opening moves for diversity. Every decision state of both seats is
labelled with the teacher's move (canonical tie-break). Output: gzip JSONL, one record per state.

python -m training.sft.gen_data --games 5000 --seed0 1000000 --workers 16 --out ~/data/azul-llm/sft/train.jsonl.gz
"""

import argparse
import gzip
import json
import time
from multiprocessing import Pool
from random import Random

from azul_env import AzulEnv
from azul_env.text import render_prompt

BEHAVIOURS = (("teacher", 0.40), ("teacher_eps", 0.25), ("greedy", 0.20), ("random", 0.15))
_AGENTS = {}


def _agent(spec):
    if spec not in _AGENTS:
        from agents.classical import make_agent
        _AGENTS[spec] = make_agent(spec)
    return _AGENTS[spec]


def _pick(rng):
    x, acc = rng.random(), 0.0
    for name, p in BEHAVIOURS:
        acc += p
        if x < acc:
            return name
    return BEHAVIOURS[-1][0]


def play(args):
    seed, teacher_spec, eps = args
    rng = Random(seed * 7919 + 1)
    behaviours = [_pick(rng), _pick(rng)]
    n_random_open = rng.randint(0, 4)
    teacher = _agent(teacher_spec)
    env = AzulEnv()
    turn = env.reset(seed)
    out, ply = [], 0
    while not turn["terminated"]:
        seat = turn["current_player"]
        scores = teacher.scores(turn)
        label = min(a for v, a in scores if v >= scores[0][0] - 1e-9)
        out.append({
            "seed": seed, "ply": ply, "seat": seat, "round": turn["observation"]["round_number"],
            "prompt": render_prompt(turn["observation"], seat), "action": label,
            "legal": turn["legal_action_ids"], "behaviour": behaviours[seat],
            "top": [[round(v, 2), a] for v, a in scores[:5]],
        })
        b = behaviours[seat]
        legal = turn["legal_action_ids"]
        if ply < n_random_open or b == "random" or (b == "teacher_eps" and rng.random() < eps):
            action = rng.choice(legal)
        elif b == "greedy":
            action = _agent("greedy").act(turn)
        else:
            action = label
        turn = env.step(action)
        ply += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--seed0", type=int, default=1_000_000)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    jobs = [(args.seed0 + i, args.teacher, args.eps) for i in range(args.games)]
    t, n = time.time(), 0
    with Pool(args.workers) as pool, gzip.open(args.out, "wt") as f:
        for g, recs in enumerate(pool.imap_unordered(play, jobs, chunksize=4)):
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += len(recs)
            if (g + 1) % 250 == 0:
                print(f"{g + 1}/{args.games} games, {n} positions, {time.time() - t:.0f}s", flush=True)
    print(f"done: {n} positions in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
