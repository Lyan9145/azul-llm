"""Paired comparison of two agents evaluated on the same seeds and seats.

For each opponent, games are paired by (seed, seat). Reports the mean difference in own score,
win rate and opponent score, with 95% bootstrap CIs that resample seeds (both seats together).

python -m evaluation.compare --a ~/data/azul-llm/eval/rl1 --b ~/data/azul-llm/eval/dagger1 --mode raw
"""

import argparse
import json
import os

import numpy as np


def load_games(path: str) -> dict:
    out = {}
    with open(path) as f:
        next(f)  # meta line
        for line in f:
            r = json.loads(line)
            seat = r["seat_of_a"]
            win = 1.0 if r["winners"] == [seat] else 0.5 if len(r["winners"]) == 2 else 0.0
            out[(r["seed"], seat)] = (r["scores"][seat], r["scores"][1 - seat], win)
    return out


def paired(a: dict, b: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    keys = sorted(set(a) & set(b))
    d = np.array([[a[k][i] - b[k][i] for i in range(3)] for k in keys])  # own, opp, win
    seeds = np.array([k[0] for k in keys])
    uniq, inv = np.unique(seeds, return_inverse=True)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv, d)
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    mean = d.mean(0)
    return {"pairs": len(keys), **{f"d_{n}": float(mean[i]) for i, n in enumerate(("own", "opp", "win"))},
            **{f"d_{n}_ci": [float(lo[i]), float(hi[i])] for i, n in enumerate(("own", "opp", "win"))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="eval dir of agent A")
    ap.add_argument("--b", required=True, help="eval dir of agent B (baseline)")
    ap.add_argument("--mode", default="raw")
    ap.add_argument("--mode_b", default=None, help="decoding mode for B (default: --mode)")
    ap.add_argument("--opponents", default="random,greedy,teacher",
                    help="comma-separated, or semicolon-separated when a spec contains commas")
    args = ap.parse_args()
    name_a, name_b = os.path.basename(os.path.normpath(args.a)), os.path.basename(os.path.normpath(args.b))
    for opp in args.opponents.split(";" if ";" in args.opponents else ","):
        fname = opp.replace(":", "_")  # as written by evaluation.eval_llm
        fa = os.path.join(args.a, f"games_{args.mode}_{fname}.jsonl")
        fb = os.path.join(args.b, f"games_{args.mode_b or args.mode}_{fname}.jsonl")
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        r = paired(load_games(fa), load_games(fb))
        print(f"{name_a} - {name_b} vs {opp[:24]:<8} n={r['pairs']:4d}  own {r['d_own']:+5.2f} "
              f"[{r['d_own_ci'][0]:+.2f}, {r['d_own_ci'][1]:+.2f}]  opp {r['d_opp']:+5.2f} "
              f"[{r['d_opp_ci'][0]:+.2f}, {r['d_opp_ci'][1]:+.2f}]  win {100 * r['d_win']:+5.1f} "
              f"[{100 * r['d_win_ci'][0]:+.1f}, {100 * r['d_win_ci'][1]:+.1f}] pts")


if __name__ == "__main__":
    main()
