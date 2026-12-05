"""Probe agents for headroom estimates (exploratory; not used by the training code).

  endaware:R=6,P=30[,base=teacher]
      The teacher, but its value gets -P if *its own* wall would hold a full row at the end of a
      round < R. It delays the game end.
  mcroll:k=6,n=8[,cand=teacher][,roll=greedy|g05][,opp=<spec>][,a=0.5][,w=5]
      Monte Carlo rollout agent. It takes the candidate searcher's top-k moves and follows each with
      n full-game rollouts: `roll` plays our seat, `opp` (default: `roll`) plays the opponent's.
      The unseen bag is reshuffled before anything past the current deal is simulated, and the
      same n shuffles are used for every candidate (common random numbers).
      It picks the candidate with the best mean of own - a*opp + w*win (w in {+1, 0, -1}).
      The defaults a=0.5, w=5 are the RL reward x 20.
  g05
      1-ply search with alpha 0.5, partial-line credit 0.5 and marker credit 1 (a held-out
      opponent).

Importing this module patches agents.classical.make_agent and makes the env attach the live
GameState to every turn dict as "_state", which the MC agent clones. Only the bag order is hidden
information. The bag's colour counts and the discard pile are public in real Azul.
"""
import copy
import random

import agents.classical as C
from agents import sim
from azul_env.observation import build_turn

_orig_make = C.make_agent


def _kv(spec):
    out = {}
    if ":" in spec:
        for kv in spec.split(":", 1)[1].split(","):
            k, v = kv.split("=")
            out[k] = v
    return out


class EndAwareAgent(C.SearchAgent):
    def __init__(self, R, P, base="teacher"):
        super().__init__(name=f"endaware{R}", **C.PRESETS[base])
        ev = self.eval
        orig_value = ev.value

        def value(st, seat, final_round):
            v = orig_value(st, seat, final_round)
            if st.round_number < R:
                rows, _, _ = sim.settle(st.boards[seat])
                if any(r == 31 for r in rows):
                    v -= P
            return v
        ev.value = value


# The MC agent clones the true GameState, so the env attaches it to every turn dict. The agent
# reshuffles the bag (the only hidden information) before simulating anything past the current deal.
import azul_env.env as _envmod

def _build_turn_with_state(state):
    t = build_turn(state)
    t["_state"] = state
    return t

_envmod.build_turn = _build_turn_with_state


def _hide_bag(st, rng_seed):
    random.Random(rng_seed).shuffle(st.bag.tiles)   # unseen bag order is hidden information
    st.bag.rng = random.Random(rng_seed + 1)


def _play_out(st, pol_me, me, pol_opp=None):
    pol_opp = pol_opp or pol_me
    while not st.finished:
        pol = pol_me if st.current_player == me else pol_opp
        st.apply_action(pol.act(build_turn(st)))
    return st


class MCRolloutAgent:
    name = "mcroll"

    def __init__(self, k=6, n=8, cand="teacher", roll="greedy", alpha=0.5, win=5.0, opp=None, seed=0):
        self.k, self.n = k, n
        self.alpha, self.win = alpha, win
        self.cand = _orig_make(cand)
        self.greedy = ROLL_POLICIES[roll]()
        # opponent model inside rollouts (default: same policy as our own continuation)
        self.opp = None if opp is None else (ROLL_POLICIES[opp]() if opp in ROLL_POLICIES else _orig_make(opp))
        self.seed = seed

    def act(self, turn):
        st0 = turn["_state"]
        me = st0.current_player
        scored = self.cand.scores(turn)
        cands = [a for _, a in scored[: self.k]]
        if len(cands) == 1:
            return cands[0]
        base_seed = hash((turn["observation"]["round_number"], len(st0.bag.tiles), tuple(cands))) & 0xFFFFFF
        best, best_v = cands[0], float("-inf")
        for a in cands:
            tot = 0.0
            for j in range(self.n):
                s1 = copy.deepcopy(st0)
                _hide_bag(s1, base_seed * 131 + j)
                s1.apply_action(a)
                fin = _play_out(s1, self.greedy, me, self.opp)
                own, opp = fin.boards[me].score, fin.boards[1 - me].score
                w = fin.winners()
                win = 1.0 if w == [me] else (0.0 if len(w) == 2 else -1.0)
                tot += own - self.alpha * opp + self.win * win
            v = tot / self.n
            if v > best_v:
                best, best_v = a, v
        return best


# rollout policies (both seats); "g05" = 1-ply with alpha 0.5, partial-line and marker credit
ROLL_POLICIES = {
    "greedy": lambda: _orig_make("greedy"),
    "g05": lambda: C.SearchAgent(depth=1, alpha=0.5, w_partial=0.5, w_marker=1.0, name="g05"),
}


def make_agent(spec, seed=None):
    if spec.startswith("endaware"):  # agents.classical.EndAwareEvaluator (the old EndAwareAgent's value
        return _orig_make(spec, seed)  # override is bypassed by the optimised search's child_values)
    if spec.startswith("mcroll"):
        kv = _kv(spec)
        return MCRolloutAgent(int(kv.get("k", 6)), int(kv.get("n", 8)), kv.get("cand", "teacher"), kv.get("roll", "greedy"),
                              float(kv.get("a", 0.5)), float(kv.get("w", 5.0)), kv.get("opp"))
    if spec == "g05":
        return ROLL_POLICIES["g05"]()
    return _orig_make(spec, seed)


C.make_agent = make_agent
