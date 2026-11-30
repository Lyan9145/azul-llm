"""Replay saved arena games and decompose each side's score by source and round."""
import json, sys, os
from collections import defaultdict
import numpy as np
from azul_env import AzulEnv
from azul_env.game import player_board as pbm
from azul_env.game.tiles import FLOOR_PENALTIES, WALL_PATTERN, TileColor

REC = {}

def resolve(self):
    discarded, gained, placed = [], 0, 0
    for row, line in enumerate(self.pattern_lines):
        if line is None or line[1] != row + 1:
            continue
        color, count = line
        column = WALL_PATTERN[row].index(color)
        self.wall[row, column] = True
        pts = self._placement_score(row, column)
        gained += pts; placed += 1
        self.score += pts
        discarded.extend([color] * (count - 1))
        self.pattern_lines[row] = None
    penalty = sum(FLOOR_PENALTIES[:len(self.floor_line)])
    before = self.score
    self.score = max(0, self.score - penalty)
    ft = sum(1 for t in self.floor_line if t != TileColor.STARTING_PLAYER)
    REC.setdefault(id(self), []).append((gained, placed, before - self.score, ft))
    discarded.extend(t for t in self.floor_line if t != TileColor.STARTING_PLAYER)
    self.floor_line.clear()
    return discarded

pbm.PlayerBoard.resolve_round = resolve

def analyse(path, seeds=None):
    lines = open(path).read().splitlines()
    meta = json.loads(lines[0])["meta"]
    out = defaultdict(list)
    for l in lines[1:]:
        r = json.loads(l)
        if seeds and not seeds[0] <= r["seed"] < seeds[1]:
            continue
        REC.clear()
        env = AzulEnv(); env.reset(r["seed"])
        for a in r["actions"]:
            env.step(a)
        st = env._state
        for side, seat in (("A", r["seat_of_a"]), ("B", 1 - r["seat_of_a"])):
            b = st.boards[seat]
            rec = REC[id(b)]
            rows = b.completed_rows(); cols = int(b.wall.all(axis=0).sum())
            colors = sum(all(b.wall[rr, p.index(c)] for rr, p in enumerate(WALL_PATTERN)) for c in WALL_PATTERN[0])
            leftover = sum(ln[1] for ln in b.pattern_lines if ln is not None)
            out[side + "score"].append(b.score)
            out[side + "place"].append(sum(x[0] for x in rec))
            out[side + "pen"].append(sum(x[2] for x in rec))
            out[side + "floor_tiles"].append(sum(x[3] for x in rec))
            out[side + "bonus"].append(2 * rows + 7 * cols + 10 * colors)
            out[side + "rows"].append(rows); out[side + "cols"].append(cols); out[side + "colors"].append(colors)
            out[side + "wall"].append(int(b.wall.sum())); out[side + "leftover"].append(leftover)
            for k in range(5):
                out[side + f"r{k+1}"].append(rec[k][0] - rec[k][2] if k < len(rec) else 0)
            out[side + "ender"].append(1.0 if rows > 0 else 0.0)
    return meta, {k: float(np.mean(v)) for k, v in out.items()}

if __name__ == "__main__":
    # usage: decompose.py [--seeds lo:hi] games_*.jsonl ...
    args, seeds = sys.argv[1:], None
    if args and args[0] == "--seeds":
        seeds = tuple(int(x) for x in args[1].split(":"))
        args = args[2:]
    for path in args:
        meta, m = analyse(path, seeds)
        name = "%s vs %s" % (meta["a"].split("[")[0][:26], meta["b"][:10])
        for side in "AB":
            print("%-40s %s score %5.1f = place %5.1f - pen %4.1f + bonus %4.1f | floor tiles %4.1f rows %.2f cols %.2f colors %.2f wall %4.1f leftover %4.1f ender %.2f | net by round %s" % (
                name, side, m[side+"score"], m[side+"place"], m[side+"pen"], m[side+"bonus"], m[side+"floor_tiles"],
                m[side+"rows"], m[side+"cols"], m[side+"colors"], m[side+"wall"], m[side+"leftover"], m[side+"ender"],
                " ".join("%.1f" % m[side+f"r{k}"] for k in range(1, 6))))
