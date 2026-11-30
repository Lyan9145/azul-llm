"""MC-teacher DAgger pilot: label the student's own states with the Monte Carlo rollout agent.

  collect (GPU):  the student plays seeded games against classical opponents; game records are saved.
  label   (CPU):  every student decision state is rebuilt by replay and labelled by MC rollouts:
                  candidates = the teacher's top-k moves plus the student's own move; each candidate
                  gets n full-game rollouts (our seat: greedy; the opponent's seat: a model of the
                  real opponent), with the unseen bag reshuffled and the same n shuffles for every
                  candidate. Label = best mean of own - alpha*opp + win_w*w, except that the
                  student's move is kept when it is within keep_margin of the best. Output is the SFT
                  record format of training/sft (prompt, action, legal, top), so train_sft.py
                  reads it directly.

python research/probes/mc_dagger.py collect --model CKPT --out DIR --games greedy:400,teacher:400,random:100
python research/probes/mc_dagger.py label --records DIR --out DIR/mc.jsonl.gz --workers 64
"""

import argparse
import copy
import glob
import gzip
import json
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- collect (GPU)
def collect(args):
    from evaluation.arena import fmt, play_match, save_records, summarize

    pool = get_context("fork").Pool(args.workers)  # fork before CUDA is initialised
    from agents.llm import LLMPlayer, load_model

    model, tok = load_model(args.model)
    os.makedirs(args.out, exist_ok=True)
    temps = [float(t) for t in args.temperatures.split(",")]
    seed = args.seed0
    for temp in temps:
        player = LLMPlayer(model, tok, mode="raw", temperature=temp, seed=seed, max_batch=256)
        for spec in args.games.split(","):
            opp, n = spec.rsplit(":", 1)
            n = max(1, int(n) // len(temps))
            seeds = list(range(seed, seed + n))
            seed += n
            t = time.time()
            recs = play_match(player, opp, seeds, pool=pool)
            s = summarize(recs)
            s.update(a=f"student[T={temp}]", b=opp, seconds=time.time() - t)
            print(fmt(s["a"], opp, s), f" {s['seconds']:.0f}s", flush=True)
            save_records(os.path.join(args.out, f"games_T{temp}_{opp}.jsonl"), recs, s)
    pool.close()


# ---------------------------------------------------------------- label (CPU)
_POL = {}


def _pol(name):
    if name not in _POL:
        from agents.classical import make_agent
        _POL[name] = make_agent(name)
    return _POL[name]


def label_one(job):
    """job = (seed, actions before the decision, opponent spec, student action, cfg)."""
    from agents.classical import RandomAgent
    from azul_env import AzulEnv
    from azul_env.text import render_prompt
    from probe_agents import _hide_bag, _play_out

    seed, prefix, opp, student_action, cfg = job
    env = AzulEnv()
    turn = env.reset(seed)
    for a in prefix:
        turn = env.step(a)
    st0 = env._state
    me = st0.current_player
    legal = turn["legal_action_ids"]
    scored = _pol(cfg["cand"]).scores(turn)
    cands = [a for _, a in scored[: cfg["k"]]]
    if student_action in legal and student_action not in cands:
        cands.append(student_action)
    model = cfg["opp_model"].get(opp, "greedy")
    own_name = cfg["roll_by_opp"].get(opp, cfg["roll"])
    vals = []
    if len(cands) == 1:
        vals = [(0.0, cands[0])]
    else:
        base = (seed * 1_000_003 + len(prefix) * 7919) & 0xFFFFFF
        own_pol = _pol(own_name)
        for a in cands:
            tot = 0.0
            for j in range(cfg["n"]):
                rs = base * 131 + j
                opp_pol = RandomAgent(rs) if model == "random" else _pol(model)
                s1 = copy.deepcopy(st0)
                _hide_bag(s1, rs)
                s1.apply_action(a)
                fin = _play_out(s1, own_pol, me, opp_pol)
                own, oth = fin.boards[me].score, fin.boards[1 - me].score
                w = fin.winners()
                win = 1.0 if w == [me] else (0.0 if len(w) == 2 else -1.0)
                tot += own - cfg["alpha"] * oth + cfg["win"] * win
            vals.append((tot / cfg["n"], a))
    vals.sort(key=lambda x: (-x[0], x[1]))
    label_action = vals[0][1]
    # conservative DAgger: keep the student's move when MC rates it within `keep_margin` of the best
    sv = [v for v, a in vals if a == student_action]
    if sv and sv[0] >= vals[0][0] - cfg["keep_margin"]:
        label_action = student_action
    return {
        "seed": seed, "ply": len(prefix), "seat": me, "round": turn["observation"]["round_number"],
        "prompt": render_prompt(turn["observation"], me), "action": label_action, "mc_best": vals[0][1],
        "legal": legal,
        "behaviour": "student", "opp": opp, "student_action": student_action,
        "top": [[round(v, 3), a] for v, a in vals],
    }


def label(args):
    import probe_agents  # noqa: F401  (rollout helpers; patches are harmless here)

    cfg = {"k": args.k, "n": args.n, "cand": "teacher", "roll": "greedy", "alpha": args.alpha, "win": args.win,
           "keep_margin": args.keep_margin,
           "opp_model": dict(kv.split("=") for kv in args.opp_model.split(",")),
           "roll_by_opp": dict(kv.split("=") for kv in args.roll_by_opp.split(",") if kv)}
    jobs = []
    for path in sorted(glob.glob(os.path.join(args.records, "games_*.jsonl"))):
        with open(path) as f:
            meta = json.loads(next(f))["meta"]
            opp = meta["b"]
            for line in f:
                r = json.loads(line)
                bad = set(r["illegal"])  # plies where a random fallback replaced an illegal output
                for ply, (a, mover) in enumerate(zip(r["actions"], r["movers"])):
                    if mover == r["seat_of_a"] and ply not in bad:
                        jobs.append((r["seed"], r["actions"][:ply], opp, a, cfg))
    if args.max_states and len(jobs) > args.max_states:
        import random
        jobs = random.Random(0).sample(jobs, args.max_states)
    print(f"{len(jobs)} student states to label, cfg {cfg}", flush=True)
    t, n_agree, n_best = time.time(), 0, 0
    with get_context("fork").Pool(args.workers) as pool, gzip.open(args.out, "wt") as out:
        for i, rec in enumerate(pool.imap_unordered(label_one, jobs, chunksize=4)):
            n_agree += rec["action"] == rec["student_action"]
            n_best += rec["mc_best"] == rec["student_action"]
            out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if (i + 1) % 2000 == 0:
                el = time.time() - t
                print(f"{i + 1}/{len(jobs)} labelled, student agrees {100 * n_agree / (i + 1):.1f}%, "
                      f"{el:.0f}s, eta {el / (i + 1) * (len(jobs) - i - 1):.0f}s", flush=True)
    m = max(1, len(jobs))
    print(f"done: {len(jobs)} states; student move kept as label {100 * n_agree / m:.1f}%, "
          f"= MC argmax {100 * n_best / m:.1f}%; {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--games", default="greedy:400,teacher:400,random:100", help="opponent:seeds (x2 seats)")
    c.add_argument("--temperatures", default="0,1.0")
    c.add_argument("--seed0", type=int, default=4_000_000)
    c.add_argument("--workers", type=int, default=16)
    lb = sub.add_parser("label")
    lb.add_argument("--records", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--k", type=int, default=6)
    lb.add_argument("--n", type=int, default=16)
    lb.add_argument("--alpha", type=float, default=0.0)
    lb.add_argument("--win", type=float, default=0.0)
    lb.add_argument("--opp_model", default="greedy=greedy,random=random,teacher=g05",
                    help="rollout model of each real opponent")
    lb.add_argument("--roll_by_opp", default="teacher=g05",
                    help="our own rollout policy per real opponent (default for others: greedy)")
    lb.add_argument("--keep_margin", type=float, default=1.0,
                    help="keep the student's move if its MC value is within this many points of the best")
    lb.add_argument("--max_states", type=int, default=0)
    lb.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else label(args)


if __name__ == "__main__":
    main()
