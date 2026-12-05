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

--labeller self_mask (default; the endaware labels above were hard to learn and hurt general play):
  the vs-random games are played by the student itself with the early row-completing moves masked
  out (constrained decoding over the remaining legal moves; research/probes/delay_mask.py). The label
  at every visited state is that masked argmax: kind "delay" where the mask changed the student's
  argmax, else "keep". With T > 0 the played move is sampled from the masked policy, and the label is
  still the masked argmax. The states therefore come from the target policy, rounds 6+ included.

python -m training.sft.endgame_dagger --model CKPT --out DIR/round1.jsonl.gz \
    --games random:1600,greedy:300,teacher:300 --seed0 5000000
"""

import argparse
import gzip
import json
import time
import zlib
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
        action = student_action
        # contrast anchors: vs an opponent that can end the game, completing a row early is kept
        kind = "anchor_complete" if completes_row_early(turn, student_action, cfg["R"]) else "anchor"
    return {"seed": seed, "ply": len(prefix), "seat": seat, "round": rnd, "opp": opp, "kind": kind,
            "prompt": render_prompt(turn["observation"], seat), "action": action, "legal": legal,
            "behaviour": "student", "student_action": student_action, "temperature": temp}


class _SelfMaskRecorder:
    """Batched player for play_match: plays the student's masked policy and records labels."""

    def __init__(self, greedy_player, sample_player, R, temp, out):
        self.g, self.s, self.R, self.temp, self.out = greedy_player, sample_player, R, temp, out

    def act_batch(self, turns):
        legal = [t["legal_action_ids"] for t in turns]
        allowed = [[a for a in lg if not completes_row_early(t, a, self.R)] or lg for t, lg in zip(turns, legal)]
        prompts = [self.g.prompt_ids(t) for t in turns]
        full = self.g.decide_ids(prompts, legal)
        masked = [d.action for d in full]
        redo = [i for i, (a, al) in enumerate(zip(masked, allowed)) if a not in al]
        if redo:
            for i, d in zip(redo, self.g.decide_ids([prompts[i] for i in redo], [allowed[i] for i in redo])):
                masked[i] = d.action
        played = masked if self.temp == 0 else [d.action for d in self.s.decide_ids(prompts, allowed)]
        redo_set = set(redo)
        for i, t in enumerate(turns):
            seat = t["current_player"]
            prompt = render_prompt(t["observation"], seat)
            self.out.append({"seed": zlib.crc32(prompt.encode()), "seat": seat,
                             "round": t["observation"]["round_number"], "opp": "random",
                             "kind": "delay" if i in redo_set else "keep", "prompt": prompt,
                             "action": masked[i], "legal": legal[i], "behaviour": "student_masked",
                             "student_action": full[i].action, "temperature": self.temp})
        return [(a, None) for a in played]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", default="random:1600,greedy:300,teacher:300",
                    help="opponent:seeds per temperature for random; anchors are played at T=0 only")
    ap.add_argument("--temperatures", default="0,1.0", help="temperatures for the vs-random games")
    ap.add_argument("--seed0", type=int, default=5_000_000)
    ap.add_argument("--R", type=int, default=7)
    ap.add_argument("--P", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--labeller", default="self_mask", choices=["self_mask", "endaware"])
    args = ap.parse_args()
    pool = get_context("fork").Pool(args.workers)  # fork before CUDA is initialised

    from agents.llm import LLMPlayer, load_model
    from evaluation.arena import play_match, summarize

    model, tok = load_model(args.model)
    cfg = {"R": args.R, "labeller": f"endaware:R={args.R},P={args.P:g}"}
    t0 = time.time()
    jobs, seed, direct = [], args.seed0, []
    for spec in args.games.split(","):
        opp, n = spec.rsplit(":", 1)
        temps = [float(t) for t in args.temperatures.split(",")] if opp == "random" else [0.0]
        for temp in temps:
            player = LLMPlayer(model, tok, mode="raw", temperature=temp, seed=seed, max_batch=512)
            seeds = list(range(seed, seed + int(n)))
            seed += int(n)
            if opp == "random" and args.labeller == "self_mask":
                g = LLMPlayer(model, tok, mode="constrained", temperature=0.0, max_batch=512)
                smp = LLMPlayer(model, tok, mode="constrained", temperature=temp, seed=seed, max_batch=512) if temp else None
                recs = play_match(_SelfMaskRecorder(g, smp, args.R, temp, direct), opp, seeds, pool=pool)
                s = summarize(recs)
                print(f"T={temp} masked vs {opp}: n={s['games']} score {s['score_a']:.1f} vs {s['score_b']:.1f} "
                      f"rounds {sum(r.rounds for r in recs) / len(recs):.2f} {time.time() - t0:.0f}s", flush=True)
                continue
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
    import itertools
    with gzip.open(args.out, "wt") as f:
        for rec in itertools.chain(direct, pool.imap(label_job, jobs, chunksize=32)):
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
