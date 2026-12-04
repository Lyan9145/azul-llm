"""Seeded, seat-swapped Azul matches between any two players, with paired statistics.

Players are either classical agents (spec strings for agents.classical.make_agent) or a batched
policy object with `act_batch(turns) -> list[(action_id | None, raw_text)]` (the LLM player).
Many games run in lockstep. At every tick, all games where the batched player is to move go to
the GPU in one batch, while classical moves are computed in a process pool.

An illegal or unparsable LLM output is recorded, and then a uniformly random legal move (seeded)
is played so the game continues.

CLI (classical only):  python -m evaluation.arena --a greedy --b random --seeds 30000:30100
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from random import Random

import numpy as np

from azul_env import AzulEnv

_WORKER_AGENTS: dict = {}


def _classical_act(args):
    spec, turn = args
    agent = _WORKER_AGENTS.get(spec)
    if agent is None:
        from agents.classical import make_agent
        agent = _WORKER_AGENTS[spec] = make_agent(spec)
    return agent.act(turn)


@dataclass
class GameRecord:
    seed: int
    seat_of_a: int
    actions: list = field(default_factory=list)
    movers: list = field(default_factory=list)
    illegal: list = field(default_factory=list)   # indices into actions where A's output was illegal
    raw: list = field(default_factory=list)       # A's raw outputs (LLM only)
    scores: list | None = None
    winners: list | None = None
    rounds: int = 0


def _is_batched(player) -> bool:
    return hasattr(player, "act_batch")


def play_match(player_a, player_b, seeds, pool: Pool | None = None, swap: bool = True,
               log_raw: bool = False, max_batch: int = 4096) -> list[GameRecord]:
    """Play every seed with A in seat 0 and (if swap) again with A in seat 1."""
    jobs = [(s, 0) for s in seeds] + ([(s, 1) for s in seeds] if swap else [])
    envs, turns, recs = [], [], []
    for seed, seat_a in jobs:
        env = AzulEnv()
        envs.append(env)
        turns.append(env.reset(seed))
        recs.append(GameRecord(seed=seed, seat_of_a=seat_a))
    fallback = [Random(10_007 * s + seat) for s, seat in jobs]
    # the "random" opponent draws from a per-game seeded stream (in this process), so evaluations are
    # reproducible and checkpoints are compared on the same random moves (an unseeded RandomAgent in
    # the pool made dev evals vs random noisy).
    rand_rng = [Random(7_919 * s + 104_729 * seat + 1) for s, seat in jobs]
    players = {0: player_a, 1: player_b}
    active = list(range(len(jobs)))
    while active:
        # who moves in each active game: 0 = A, 1 = B
        need = {0: [], 1: []}
        for g in active:
            mover_is_b = turns[g]["current_player"] != recs[g].seat_of_a
            need[int(mover_is_b)].append(g)
        chosen: dict[int, tuple[int, bool, str | None]] = {}
        async_res = {}
        for side in (0, 1):
            p = players[side]
            if not need[side] or _is_batched(p):
                continue
            if p == "random":
                for g in need[side]:
                    chosen[g] = (rand_rng[g].choice(turns[g]["legal_action_ids"]), False, None)
                continue
            args = [(p, turns[g]) for g in need[side]]
            if pool is not None:
                async_res[side] = pool.map_async(_classical_act, args, chunksize=max(1, len(args) // 64))
            else:
                async_res[side] = None
                for g, a in zip(need[side], map(_classical_act, args)):
                    chosen[g] = (a, False, None)
        for side in (0, 1):
            p = players[side]
            if need[side] and _is_batched(p):
                for i in range(0, len(need[side]), max_batch):
                    part = need[side][i:i + max_batch]
                    outs = p.act_batch([turns[g] for g in part])
                    for g, (a, raw) in zip(part, outs):
                        legal = turns[g]["legal_action_ids"]
                        if a is None or a not in legal:
                            chosen[g] = (fallback[g].choice(legal), True, raw)
                        else:
                            chosen[g] = (a, False, raw)
        for side, res in async_res.items():
            if res is not None:
                for g, a in zip(need[side], res.get()):
                    chosen[g] = (a, False, None)
        still = []
        for g in active:
            a, bad, raw = chosen[g]
            rec = recs[g]
            mover = turns[g]["current_player"]
            if mover == rec.seat_of_a:
                if bad:
                    rec.illegal.append(len(rec.actions))
                if log_raw and raw is not None:
                    rec.raw.append(raw)
            rec.actions.append(a)
            rec.movers.append(mover)
            turns[g] = envs[g].step(a)
            if turns[g]["terminated"]:
                rec.scores = turns[g]["result"]["scores"]
                rec.winners = turns[g]["result"]["winners"]
                rec.rounds = turns[g]["observation"]["round_number"]
            else:
                still.append(g)
        active = still
    return recs


def _bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """95% CI of the mean, resampling seeds (both seat orders of a seed stay together)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(recs: list[GameRecord]) -> dict:
    sa = np.array([r.scores[r.seat_of_a] for r in recs], dtype=float)
    sb = np.array([r.scores[1 - r.seat_of_a] for r in recs], dtype=float)
    win = np.array([1.0 if r.winners == [r.seat_of_a] else 0.5 if len(r.winners) == 2 else 0.0 for r in recs])
    seeds = np.array([r.seed for r in recs])
    a_moves = sum(sum(1 for m in r.movers if m == r.seat_of_a) for r in recs)
    illegal = sum(len(r.illegal) for r in recs)
    return {
        "games": len(recs),
        "score_a": float(sa.mean()), "score_a_ci": _bootstrap_ci(sa, seeds),
        "score_b": float(sb.mean()),
        "diff": float((sa - sb).mean()), "diff_ci": _bootstrap_ci(sa - sb, seeds),
        "win_a": float(win.mean()), "win_a_ci": _bootstrap_ci(win, seeds),
        "illegal_rate": illegal / max(1, a_moves),
        "games_with_illegal": float(np.mean([bool(r.illegal) for r in recs])),
        "moves": float(np.mean([len(r.actions) for r in recs])),
        "rounds": float(np.mean([r.rounds for r in recs])),
    }


def fmt(name_a: str, name_b: str, s: dict) -> str:
    lo, hi = s["score_a_ci"]
    wl, wh = s["win_a_ci"]
    return (f"{name_a:>28} vs {name_b:<10} n={s['games']:4d}  score {s['score_a']:5.1f} [{lo:4.1f},{hi:4.1f}]"
            f" vs {s['score_b']:5.1f}  diff {s['diff']:+5.1f}  win {100 * s['win_a']:5.1f}% [{100 * wl:.0f},{100 * wh:.0f}]"
            f"  illegal {100 * s['illegal_rate']:.2f}%  rounds {s['rounds']:.1f}")


def parse_seeds(text: str) -> list[int]:
    lo, hi = text.split(":")
    return list(range(int(lo), int(hi)))


def save_records(path: str, recs: list[GameRecord], meta: dict) -> None:
    with open(path, "w") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in recs:
            f.write(json.dumps(r.__dict__) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="semicolon-separated agent specs for side A")
    ap.add_argument("--b", default="random;greedy", help="semicolon-separated opponent specs")
    ap.add_argument("--seeds", default="30000:30100")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="jsonl summary output")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    with Pool(args.workers) as pool:
        for a in args.a.split(";"):
            for b in args.b.split(";"):
                t = time.time()
                recs = play_match(a, b, seeds, pool=pool)
                s = summarize(recs)
                s.update(a=a, b=b, seconds=time.time() - t)
                print(fmt(a, b, s), f" {s['seconds']:.0f}s", flush=True)
                if args.out:
                    with open(args.out, "a") as f:
                        f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
