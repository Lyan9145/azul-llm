"""Calibrate classical baselines on AzulEnv: random, greedy (1-ply), and 2-ply minimax.

Prints mean scores, win rates (ties = 0.5), game length and speed for several matchups,
playing every seed twice with seats swapped. CPU only.
Usage: python research/calibrate_baselines.py --games 200 --workers 16
"""

import argparse
import time
from multiprocessing import Pool
from random import Random

import numpy as np

from azul_env.game.player_board import PlayerBoard
from azul_env.game.state import GameState
from azul_env.game.tiles import TileBag, WALL_PATTERN, FLOOR_PENALTIES


# ---------- cheap state cloning (internal API, research only) ----------
def clone_board(b: PlayerBoard) -> PlayerBoard:
    n = PlayerBoard.__new__(PlayerBoard)
    n.pattern_lines = list(b.pattern_lines)
    n.wall = b.wall.copy()
    n.floor_line = list(b.floor_line)
    n.score = b.score
    return n


def clone_state(s: GameState) -> GameState:
    n = GameState.__new__(GameState)
    n.bag = TileBag.__new__(TileBag)
    n.bag.rng = Random()
    n.bag.rng.setstate(s.bag.rng.getstate())
    n.bag.tiles = list(s.bag.tiles)
    n.discard = list(s.discard)
    n.boards = [clone_board(b) for b in s.boards]
    n.center = list(s.center)
    n.factories = [list(f) for f in s.factories]
    n.round_number = s.round_number
    n.next_starting_player = s.next_starting_player
    n.finished = s.finished
    n.current_player = s.current_player
    n.marker_in_center = s.marker_in_center
    return n


# ---------- evaluation: "heuristic 0" (settle full lines + floor + end bonus) ----------
def projected_score(b: PlayerBoard, partial_weight: float = 0.0) -> float:
    t = clone_board(b)
    score_before_floor = t.score
    for row, line in enumerate(t.pattern_lines):
        if line is None or line[1] != row + 1:
            continue
        col = WALL_PATTERN[row].index(line[0])
        t.wall[row, col] = True
        score_before_floor += t._placement_score(row, col)
    penalty = sum(FLOOR_PENALTIES[: len(t.floor_line)])
    s = max(0, score_before_floor - penalty) + t.end_game_bonus()
    if partial_weight:
        for row, line in enumerate(t.pattern_lines):
            if line is not None and line[1] < row + 1:
                s += partial_weight * line[1] / (row + 1)
    return s


def evaluate(state: GameState, seat: int, partial_weight: float) -> float:
    if state.finished:
        return float(state.boards[seat].score - state.boards[1 - seat].score)
    me = projected_score(state.boards[seat], partial_weight)
    opp = projected_score(state.boards[1 - seat], partial_weight)
    return me - opp


# ---------- agents ----------
class RandomAgent:
    def __init__(self, seed):
        self.rng = Random(seed)

    def act(self, state):
        return self.rng.choice(state.legal_action_ids())


class GreedyAgent:
    """1-ply: maximise own projected score diff after the move."""

    def __init__(self, seed, partial_weight=1.0):
        self.rng = Random(seed)
        self.pw = partial_weight

    def act(self, state):
        seat = state.current_player
        best, best_v = [], -1e9
        for a in state.legal_action_ids():
            n = clone_state(state)
            n.apply_action(a)
            v = evaluate(n, seat, self.pw)
            if v > best_v + 1e-9:
                best, best_v = [a], v
            elif abs(v - best_v) <= 1e-9:
                best.append(a)
        return self.rng.choice(best)


class Minimax2Agent:
    """2-ply: my move, opponent's best greedy reply (if the round continues)."""

    def __init__(self, seed, partial_weight=1.0, top_k=12):
        self.rng = Random(seed)
        self.pw = partial_weight
        self.top_k = top_k

    def act(self, state):
        seat = state.current_player
        scored = []
        for a in state.legal_action_ids():
            n = clone_state(state)
            n.apply_action(a)
            scored.append((evaluate(n, seat, self.pw), a, n))
        scored.sort(key=lambda x: -x[0])
        best, best_v = [], -1e9
        for v1, a, n in scored[: self.top_k]:
            if n.finished or n.current_player == seat:  # round ended / we move again
                v = v1
            else:
                v = min(
                    evaluate(_after(n, b), seat, self.pw) for b in n.legal_action_ids()
                )
            if v > best_v + 1e-9:
                best, best_v = [a], v
            elif abs(v - best_v) <= 1e-9:
                best.append(a)
        return self.rng.choice(best)


def _after(state, a):
    n = clone_state(state)
    n.apply_action(a)
    return n


AGENTS = {"random": RandomAgent, "greedy": GreedyAgent, "minimax2": Minimax2Agent}


def play(args):
    name0, name1, seed = args
    state = GameState(seed)
    agents = [AGENTS[name0](seed * 2 + 1), AGENTS[name1](seed * 2 + 2)]
    moves = 0
    t = time.time()
    while not state.finished:
        state.apply_action(agents[state.current_player].act(state))
        moves += 1
        assert moves < 500
    scores = [b.score for b in state.boards]
    return scores, state.winners(), moves, state.round_number, time.time() - t


def matchup(a, b, games, workers):
    jobs = [(a, b, s) for s in range(1000, 1000 + games)] + [(b, a, s) for s in range(1000, 1000 + games)]
    with Pool(workers) as p:
        res = p.map(play, jobs)
    sa, sb, wa, moves, rounds, secs = [], [], [], [], [], []
    for i, (scores, winners, m, r, dt) in enumerate(res):
        ia = 0 if i < games else 1
        sa.append(scores[ia]); sb.append(scores[1 - ia])
        wa.append(1.0 if winners == [ia] else 0.5 if len(winners) == 2 else 0.0)
        moves.append(m); rounds.append(r); secs.append(dt)
    sa, sb, wa = map(np.array, (sa, sb, wa))
    se = 1.96 * wa.std(ddof=1) / np.sqrt(len(wa))
    print(f"{a:>9} vs {b:<9} n={len(wa):4d}  score {sa.mean():5.1f} vs {sb.mean():5.1f}  "
          f"diff {np.mean(sa - sb):+5.1f}  win% {100 * wa.mean():5.1f}±{100 * se:.1f}  "
          f"moves {np.mean(moves):.0f} rounds {np.mean(rounds):.1f}  sec/game {np.mean(secs):.2f}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pairs", default="random:random,greedy:random,greedy:greedy,minimax2:random,minimax2:greedy")
    args = ap.parse_args()
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        matchup(a, b, args.games, args.workers)
