"""MC distillation v2 (research/PLAN2.md section 5, step 3): soft Monte Carlo targets on the student's states.

  collect (GPU): the student plays seeded games (research/probes/mc_dagger.collect).
  sample  (GPU): every student decision state vs an MC-labelled opponent is rebuilt by replay, and the
                 student samples --k_samples extra moves at T=1 (candidates the student itself considers).
  label   (CPU): candidates = teacher top-k + the student's move + its samples. Each candidate gets n
                 full-game rollouts with the same bag reshuffles (common random numbers); close calls
                 (top two within --close points) get --n_close more rollouts for the leading candidates.
                 Our seat is played by --roll_me, the opponent by --roll_opp: a generic model, not the
                 real opponent, so the labels target general strength. Value = own - alpha*opp + win_w*win
                 (points, from the decision state). Soft target = softmax(value / tau) over candidates.
                 States vs --anchor_opps (default random) are not rolled out: the student's own move is
                 the label ("anchor"), which preserves its game-end control vs random.
  mix:           train/val gzip JSONL for train_sft.py: soft = one weighted record per candidate with
                 p >= --p_min (weights renormalised; train_sft --use_weights), hard = the MC argmax.

python -m training.sft.mc_distill collect --model CKPT --out DIR --games greedy:1000,teacher:1000,random:300
python -m training.sft.mc_distill sample  --model CKPT --records DIR
python -m training.sft.mc_distill label   --records DIR --workers 80
python -m training.sft.mc_distill mix     --labels DIR/labels.jsonl.gz [...] --out DIR/mix --target soft
"""

import argparse
import glob
import gzip
import json
import math
import os
import pickle
import random
import sys
import time
from collections import Counter
from multiprocessing import get_context

ROLL_OPP = "search:depth=1,alpha=0.25,w_partial=0.5,w_marker=0.5"


def _jobs_from_records(records_dir):
    """(seed, prefix, opp, student_action) for every legal student decision in the collected games."""
    jobs = []
    for path in sorted(glob.glob(os.path.join(records_dir, "games_*.jsonl"))):
        with open(path) as f:
            opp = json.loads(next(f))["meta"]["b"]
            for line in f:
                r = json.loads(line)
                bad = set(r["illegal"])
                for ply, (a, mover) in enumerate(zip(r["actions"], r["movers"])):
                    if mover == r["seat_of_a"] and ply not in bad:
                        jobs.append((r["seed"], r["actions"][:ply], opp, a))
    return jobs


def _replay(seed, prefix):
    from azul_env import AzulEnv
    env = AzulEnv()
    turn = env.reset(seed)
    for a in prefix:
        turn = env.step(a)
    return env, turn


def _prompt_job(job):
    from azul_env.text import render_prompt
    seed, prefix, opp, sa = job
    _, turn = _replay(seed, prefix)
    return render_prompt(turn["observation"], turn["current_player"]), turn["legal_action_ids"]


# ---------------------------------------------------------------- collect / sample (GPU)
def collect(args):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../research/probes"))
    from mc_dagger import collect as _collect
    _collect(args)


def sample(args):
    pool = get_context("fork").Pool(args.workers)  # fork before CUDA is initialised
    jobs = _jobs_from_records(args.records)
    anchor_opps = set(args.anchor_opps.split(","))
    mc_jobs = [j for j in jobs if j[2] not in anchor_opps]
    t = time.time()
    prompts = pool.map(_prompt_job, mc_jobs, chunksize=64)
    pool.close()
    print(f"{len(jobs)} student states, {len(mc_jobs)} to label by MC; prompts in {time.time() - t:.0f}s", flush=True)
    from agents.llm import LLMPlayer, load_model
    model, tok = load_model(args.model)
    player = LLMPlayer(model, tok, mode="raw", temperature=1.0, seed=args.seed, max_batch=512)
    t = time.time()
    ids = tok([p for p, _ in prompts]).input_ids
    extra = [set() for _ in mc_jobs]
    for k in range(args.k_samples):
        dec = player.decide_ids(ids, [lg for _, lg in prompts])
        for i, d in enumerate(dec):
            if d.action is not None and d.action in prompts[i][1]:
                extra[i].add(d.action)
        print(f"sample pass {k + 1}/{args.k_samples} {time.time() - t:.0f}s", flush=True)
    out = os.path.join(args.records, "jobs.jsonl.gz")
    with gzip.open(out, "wt") as f:
        for (seed, prefix, opp, sa), ex in zip(mc_jobs, extra):
            f.write(json.dumps([seed, prefix, opp, sa, sorted(ex)]) + "\n")
        for seed, prefix, opp, sa in jobs:
            if opp in anchor_opps:
                f.write(json.dumps([seed, prefix, opp, sa, []]) + "\n")
    print(f"wrote {out}; mean distinct samples {sum(map(len, extra)) / max(1, len(extra)):.2f}", flush=True)


# ---------------------------------------------------------------- label (CPU)
_POL = {}


def _pol(spec):
    if spec not in _POL:
        from agents.classical import make_agent
        _POL[spec] = make_agent(spec)
    return _POL[spec]


def _rollout(state_bytes, action, rs, me, pol_me, pol_opp, cfg):
    from training.rl.mc_value import _act
    st = pickle.loads(state_bytes)
    own0, opp0 = st.boards[me].score, st.boards[1 - me].score
    st.apply_action(action)
    random.Random(rs).shuffle(st.bag.tiles)  # the move draws nothing from the bag: same shuffle per candidate
    st.bag.rng = random.Random(rs + 1)
    rng = random.Random(rs + 2)
    while not st.finished:
        st.apply_action(_act(pol_me if st.current_player == me else pol_opp, st, rng))
    w = st.winners()
    win = 1.0 if w == [me] else (0.0 if len(w) == 2 else -1.0)
    return (st.boards[me].score - own0) - cfg["alpha"] * (st.boards[1 - me].score - opp0) + cfg["win"] * win


def label_one(job):
    from azul_env.text import render_prompt
    seed, prefix, opp, sa, extra, cfg = job
    env, turn = _replay(seed, prefix)
    me = turn["current_player"]
    legal = turn["legal_action_ids"]
    rec = {"seed": seed, "ply": len(prefix), "seat": me, "round": turn["observation"]["round_number"],
           "prompt": render_prompt(turn["observation"], me), "legal": legal, "opp": opp, "student_action": sa}
    if opp in cfg["anchor_opps"]:
        return {**rec, "kind": "anchor", "action": sa}
    cands = [a for _, a in _pol("teacher").scores(turn)[: cfg["k"]]]
    for a in [sa] + list(extra):
        if a in legal and a not in cands:
            cands.append(a)
    if len(cands) == 1:
        return {**rec, "kind": "mc", "action": cands[0], "mc_best": cands[0], "top": [[0.0, cands[0], 0]],
                "soft": [[1.0, cands[0]]]}
    sb = pickle.dumps(env._state)
    pol_me, pol_opp = _pol(cfg["roll_me"]), _pol(cfg["roll_opp"])
    base = (seed * 1_000_003 + len(prefix) * 7919) & 0xFFFFFF
    sums = {a: 0.0 for a in cands}
    cnt = {a: 0 for a in cands}

    def run(a, j0, j1):
        for j in range(j0, j1):
            sums[a] += _rollout(sb, a, base * 131 + j, me, pol_me, pol_opp, cfg)
        cnt[a] = j1

    for a in cands:
        run(a, 0, cfg["n"])
    mean = lambda a: sums[a] / cnt[a]
    order = sorted(cands, key=lambda a: (-mean(a), a))
    close = False
    if cfg["n_close"] and mean(order[0]) - mean(order[1]) < cfg["close"]:
        close = True
        lead = [a for a in order[:3] if mean(a) >= mean(order[0]) - cfg["close"]]
        for a in lead:
            run(a, cfg["n"], cfg["n"] + cfg["n_close"])
        order = sorted(cands, key=lambda a: (-mean(a), a))
    vals = [(mean(a), a) for a in order]
    m = vals[0][0]
    z = [math.exp((v - m) / cfg["tau"]) for v, _ in vals]
    s = sum(z)
    soft = [[round(x / s, 4), a] for x, (_, a) in zip(z, vals) if x / s >= 0.01]
    return {**rec, "kind": "mc", "action": vals[0][1], "mc_best": vals[0][1], "close": close,
            "top": [[round(v, 3), a, cnt[a]] for v, a in vals], "soft": soft}


def label(args):
    cfg = {"k": args.k, "n": args.n, "n_close": args.n_close, "close": args.close, "tau": args.tau,
           "alpha": args.alpha, "win": args.win, "roll_me": args.roll_me, "roll_opp": args.roll_opp,
           "anchor_opps": set(args.anchor_opps.split(","))}
    with gzip.open(os.path.join(args.records, "jobs.jsonl.gz"), "rt") as f:
        jobs = [tuple(json.loads(l)) + (cfg,) for l in f]
    random.Random(0).shuffle(jobs)  # mixes cheap anchors and long rollouts across workers
    print(f"{len(jobs)} states to label, cfg {cfg}", flush=True)
    out = args.out or os.path.join(args.records, "labels.jsonl.gz")
    t, kinds, n_best, n_mc, n_close, n_cand = time.time(), Counter(), 0, 0, 0, 0
    with get_context("fork").Pool(args.workers) as pool, gzip.open(out, "wt") as fo:
        for i, rec in enumerate(pool.imap_unordered(label_one, jobs, chunksize=2)):
            kinds[rec["kind"]] += 1
            if rec["kind"] == "mc":
                n_mc += 1
                n_best += rec["mc_best"] == rec["student_action"]
                n_close += rec.get("close", False)
                n_cand += len(rec["top"])
            fo.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if (i + 1) % 5000 == 0:
                el = time.time() - t
                print(f"{i + 1}/{len(jobs)} {el:.0f}s eta {el / (i + 1) * (len(jobs) - i - 1):.0f}s; student = MC best "
                      f"{100 * n_best / max(1, n_mc):.1f}%, close {100 * n_close / max(1, n_mc):.1f}%, "
                      f"cands {n_cand / max(1, n_mc):.1f}", flush=True)
    print(f"done {dict(kinds)}; student = MC best {100 * n_best / max(1, n_mc):.1f}%; {time.time() - t:.0f}s -> {out}",
          flush=True)


# ---------------------------------------------------------------- mix
def mix(args):
    recs = []
    for p in args.labels:
        with gzip.open(p, "rt") as f:
            recs += [json.loads(l) for l in f]
    rng = random.Random(0)
    is_val = lambda r: (r["seed"] * 2654435761) % 10 == 0
    train, val = [], []
    for r in recs:
        if r["kind"] == "anchor":
            if not is_val(r):
                train.append({**r, "weight": 1.0})
            continue
        if is_val(r):
            val.append(r)
        elif args.target == "hard":
            train.append({**r, "weight": 1.0})
        else:
            soft = [(p, a) for p, a in r["soft"]]
            if args.tau and len(r["top"]) > 1:  # recompute the softmax from the candidate values
                m = r["top"][0][0]
                z = [(math.exp((v - m) / args.tau), a) for v, a, _ in r["top"]]
                soft = [(x / sum(y for y, _ in z), a) for x, a in z]
            soft = [(p, a) for p, a in soft if p >= args.p_min]
            s = sum(p for p, _ in soft)
            for p, a in soft:
                train.append({**r, "action": a, "weight": round(p / s, 4)})
    anchors = [r for r in train if r["kind"] == "anchor"]
    other = [r for r in train if r["kind"] != "anchor"]
    if args.max_anchor and len(anchors) > args.max_anchor:
        anchors = rng.sample(anchors, args.max_anchor)
    train = other + anchors
    rng.shuffle(train)
    for name, rows in (("train", train), ("val", val)):
        with gzip.open(f"{args.out}_{name}.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    w = sum(r["weight"] for r in train)
    print(f"train {len(train)} records (weight sum {w:.0f}; {len(anchors)} anchors), val {len(val)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--games", default="greedy:1000,teacher:1000,random:300", help="opponent:seeds (x2 seats)")
    c.add_argument("--temperatures", default="0,1.0")
    c.add_argument("--seed0", type=int, default=5_000_000)
    c.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--records", required=True)
    s.add_argument("--k_samples", type=int, default=3)
    s.add_argument("--anchor_opps", default="random")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=32)
    lb = sub.add_parser("label")
    lb.add_argument("--records", required=True)
    lb.add_argument("--out", default="")
    lb.add_argument("--k", type=int, default=6)
    lb.add_argument("--n", type=int, default=64)
    lb.add_argument("--n_close", type=int, default=192)
    lb.add_argument("--close", type=float, default=2.0)
    lb.add_argument("--tau", type=float, default=2.0)
    lb.add_argument("--alpha", type=float, default=0.25)
    lb.add_argument("--win", type=float, default=2.0, help="win bonus in points (RL v3: beta 0.1 x sigma 20)")
    lb.add_argument("--roll_me", default="g05")
    lb.add_argument("--roll_opp", default=ROLL_OPP)
    lb.add_argument("--anchor_opps", default="random")
    lb.add_argument("--workers", type=int, default=80)
    m = sub.add_parser("mix")
    m.add_argument("--labels", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--target", choices=["soft", "hard"], default="soft")
    m.add_argument("--p_min", type=float, default=0.05)
    m.add_argument("--tau", type=float, default=0.0, help="re-temper soft targets (0 = as labelled)")
    m.add_argument("--max_anchor", type=int, default=0)
    args = ap.parse_args()
    {"collect": collect, "sample": sample, "label": label, "mix": mix}[args.cmd](args)


if __name__ == "__main__":
    main()
