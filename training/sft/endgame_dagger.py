"""Game-end control vs random (research/PLAN2.md step 2): DAgger with a narrow "delay filter" labeller.

The student plays seeded games. Its own decision states are labelled as follows:
  * vs `random` (an opponent that cannot end the game): the student's move is kept unless it would
    complete a wall row of its own (a full pattern line whose wall row would then be full) in a round
    before R, or it is illegal. Then the label is the end-aware teacher's move (`endaware:R=..,P=..`,
    which plays the teacher with a penalty for its own early full row). The rest of the student's play
    is left alone, because it is already stronger than the teacher's.
  * vs any other opponent (anchor, so the delay stays conditional on the opponent): the student's
    own move, from T=0 games only.
Output: SFT records (prompt, action, legal, ...) readable by training/sft/train_sft.py, plus stats.

python -m training.sft.endgame_dagger --model CKPT --out DIR/round1.jsonl.gz \
    --games random:1600,greedy:300,teacher:300 --seed0 5000000
"""

import argparse
import gzip
import json
import time
from collections import Counter
from multiprocessing import get_context

from azul_env import AzulEnv
from azul_env.text import render_prompt

_AG = {}


def _agent(spec):
    if spec not in _AG:
        from agents.classical import make_agent
        _AG[spec] = make_agent(spec)
    return _AG[spec]


def completes_row_early(turn, action, R):
    """True if `action` newly gives the mover's settled wall a full row in a round before R. A move
    made after a row-completing line is already pending is not flagged: avoiding the end was no
    longer possible there, and those states are off the corrected policy's path anyway."""
    from agents import sim
    st = sim.from_turn(turn)
    if st.round_number >= R:
        return False
    if 31 in sim.settle(st.boards[st.to_move])[0]:
        return False
    child = sim.step(st, action)
    return 31 in sim.settle(child.boards[st.to_move])[0]


def label_job(job):
    """job = (seed, prefix actions, student action, illegal, opp, temperature, cfg) -> record or None."""
    seed, prefix, student_action, illegal, opp, temp, cfg = job
    env = AzulEnv()
    turn = env.reset(seed)
    for a in prefix:
        turn = env.step(a)
    seat = turn["current_player"]
    legal = turn["legal_action_ids"]
    rnd = turn["observation"]["round_number"]
    if opp == "random":
        bad = illegal or student_action not in legal
        early = (not bad) and completes_row_early(turn, student_action, cfg["R"])
        if bad or early:
            scores = _agent(cfg["labeller"]).scores(turn)
            best = scores[0][0]
            action = min(a for v, a in scores if v >= best - 1e-9)
            kind = "illegal" if bad else "delay"
        else:
            action, kind = student_action, "keep"
    else:
        if temp != 0 or illegal or student_action not in legal:
            return None
        action, kind = student_action, "anchor"
    return {"seed": seed, "ply": len(prefix), "seat": seat, "round": rnd, "opp": opp, "kind": kind,
            "prompt": render_prompt(turn["observation"], seat), "action": action, "legal": legal,
            "behaviour": "student", "student_action": student_action, "temperature": temp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", default="random:1600,greedy:300,teacher:300",
                    help="opponent:seeds per temperature for random; anchors are played at T=0 only")
    ap.add_argument("--temperatures", default="0,1.0", help="temperatures for the vs-random games")
    ap.add_argument("--seed0", type=int, default=5_000_000)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--P", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    pool = get_context("fork").Pool(args.workers)  # fork before CUDA is initialised

    from agents.llm import LLMPlayer, load_model
    from evaluation.arena import play_match, summarize

    model, tok = load_model(args.model)
    cfg = {"R": args.R, "labeller": f"endaware:R={args.R},P={args.P:g}"}
    t0 = time.time()
    jobs, seed = [], args.seed0
    for spec in args.games.split(","):
        opp, n = spec.rsplit(":", 1)
        temps = [float(t) for t in args.temperatures.split(",")] if opp == "random" else [0.0]
        for temp in temps:
            player = LLMPlayer(model, tok, mode="raw", temperature=temp, seed=seed, max_batch=512)
            seeds = list(range(seed, seed + int(n)))
            seed += int(n)
            recs = play_match(player, opp, seeds, pool=pool)
            s = summarize(recs)
            print(f"T={temp} vs {opp}: n={s['games']} score {s['score_a']:.1f} vs {s['score_b']:.1f} "
                  f"rounds {sum(r.rounds for r in recs) / len(recs):.2f} illegal {100 * s['illegal_rate']:.2f}% "
                  f"{time.time() - t0:.0f}s", flush=True)
            for r in recs:
                bad = set(r.illegal)
                for ply, (a, mover) in enumerate(zip(r.actions, r.movers)):
                    if mover == r.seat_of_a:
                        jobs.append((r.seed, r.actions[:ply], a, ply in bad, opp, temp, cfg))
    del model
    n_kind, by_round = Counter(), Counter()
    with gzip.open(args.out, "wt") as f:
        for rec in pool.imap(label_job, jobs, chunksize=32):
            if rec is None:
                continue
            n_kind[rec["kind"]] += 1
            if rec["kind"] == "delay":
                by_round[rec["round"]] += 1
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    print(f"wrote {sum(n_kind.values())} records to {args.out}: {dict(n_kind)}; delay corrections by round "
          f"{dict(sorted(by_round.items()))}; {time.time() - t0:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
