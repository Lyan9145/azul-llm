"""Export a few typical test games as replayable JSON (for the HTML game viewer).

Picks, for each requested matchup, the game whose (own, opponent) score is closest to that
matchup's mean. It replays the game in AzulEnv and records the board before every move. For
the LLM's moves it also records the teacher's choice in the same position.

python -m evaluation.replay_export --eval_root ~/data/azul-llm/eval --out games.json
"""

import argparse
import json
import os

import numpy as np

from agents.classical import make_agent
from azul_env import AzulEnv
from azul_env.text import _MOVE_STRINGS

# (id, title, eval dir, opponent, model label)
SHOWCASE = [
    ("rl2_teacher_win", "Final model vs teacher: a typical win", "rl2", "teacher", "Final model (RL)"),
    ("rl2_teacher_loss", "Final model vs teacher: a typical loss", "rl2", "teacher", "Final model (RL)"),
    ("rl2_greedy", "Final model vs greedy: a typical game", "rl2", "greedy", "Final model (RL)"),
    ("sft1_teacher", "SFT model vs teacher (same seed and seat as game 1)", "sft1", "teacher", "SFT model"),
    ("base_teacher", "Base model vs teacher (same seed and seat as game 1)", "base_none", "teacher",
     "Base model (no training)"),
]


def load(path):
    with open(path) as f:
        next(f)
        return [json.loads(l) for l in f]


def typical(games, want=None):
    own = np.array([g["scores"][g["seat_of_a"]] for g in games], float)
    opp = np.array([g["scores"][1 - g["seat_of_a"]] for g in games], float)
    win = np.array([g["winners"] == [g["seat_of_a"]] for g in games])
    ok = np.array([g["rounds"] == 5 for g in games])
    if want is not None:
        ok &= win == want
        mo, mp = own[ok].mean(), opp[ok].mean()  # mean of wins (or losses)
    else:
        mo, mp = own.mean(), opp.mean()
    d = np.abs(own - mo) + np.abs(opp - mp) + np.where(ok, 0, 1e9)
    return games[int(d.argmin())]


def replay(g, teacher):
    env = AzulEnv()
    turn = env.reset(g["seed"])
    raws = iter(g.get("raw") or [])
    illegal = set(g["illegal"])
    moves = []
    for i, (a, mover) in enumerate(zip(g["actions"], g["movers"])):
        assert turn["current_player"] == mover and a in turn["legal_action_ids"], (g["seed"], i)
        rec = {"mover": mover, "action": a, "move": _MOVE_STRINGS[a], "n_legal": len(turn["legal_action_ids"]),
               "obs": turn["observation"]}
        if mover == g["seat_of_a"]:
            rec["raw"] = next(raws, None)
            rec["illegal"] = i in illegal
            rec["teacher"] = _MOVE_STRINGS[teacher.act(turn)]
        moves.append(rec)
        turn = env.step(a)
    assert turn["terminated"] and turn["result"]["scores"] == g["scores"], g["seed"]
    return moves, turn["observation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    teacher = make_agent("teacher", seed=0)
    out, anchor = [], None
    for gid, title, d, opp, label in SHOWCASE:
        games = load(os.path.join(args.eval_root, d, f"games_raw_{opp}.jsonl"))
        if gid == "rl2_teacher_win":
            g = typical(games, want=True)
            anchor = (g["seed"], g["seat_of_a"])
        elif gid == "rl2_teacher_loss":
            g = typical(games, want=False)
        elif gid in ("sft1_teacher", "base_teacher"):
            g = next(x for x in games if (x["seed"], x["seat_of_a"]) == anchor)
        else:
            g = typical(games)
        moves, final = replay(g, teacher)
        seat = g["seat_of_a"]
        names = [None, None]
        names[seat], names[1 - seat] = label, opp.capitalize()
        out.append({"id": gid, "title": title, "seed": g["seed"], "model_seat": seat, "names": names,
                    "scores": g["scores"], "winners": g["winners"], "moves": moves, "final": final})
        print(gid, g["seed"], seat, g["scores"], len(moves), "moves", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
