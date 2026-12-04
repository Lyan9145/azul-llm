"""Per-move state values from classical Monte Carlo rollouts (RL v3 baseline, research/PLAN2.md section 5).

V(s) = mean over n rollouts of the RL return-to-go from state s (the LLM to move):
         [(own_final - own_now) - alpha * (opp_final - opp_now)] / sigma + beta * w
Both seats are then played by fast classical policies: `me` for the LLM's seat, and a model of the
real opponent for the other seat. Before each rollout the unseen bag order is reshuffled (it is the
only hidden information), so the n rollouts differ even with deterministic policies.
V is used only as a baseline, so any bias from the classical continuation leaves the policy gradient
unbiased. The trainer calibrates V to the realised returns with a per-round linear fit.

The workers receive the pickled azul_env GameState, snapshotted at decision time.
"""

from __future__ import annotations

import pickle
import random

from agents import sim
from agents.classical import RandomAgent, SearchAgent, make_agent

_POL: dict = {}


def _policy(spec):
    if spec not in _POL:
        _POL[spec] = make_agent(spec)
    return _POL[spec]


def _act(agent, st, rng):
    """Action for the GameState `st`, without building observation dicts."""
    sst = sim.from_game_state(st)
    if isinstance(agent, RandomAgent):
        return rng.choice(sim.legal(sst))
    assert isinstance(agent, SearchAgent)
    out = agent.scores_state(sst)
    best = out[0][0]
    return min(a for v, a in out if v >= best - 1e-9)


def mc_value(job):
    """job = (state_bytes, me_spec, opp_spec, n, seed, alpha, beta, sigma) -> float."""
    state_bytes, me_spec, opp_spec, n, seed, alpha, beta, sigma = job
    st0 = pickle.loads(state_bytes)
    me = st0.current_player
    own0, opp0 = st0.boards[me].score, st0.boards[1 - me].score
    pol_me, pol_opp = _policy(me_spec), _policy(opp_spec)
    tot = 0.0
    for j in range(n):
        st = pickle.loads(state_bytes) if j else st0
        rs = seed * 131 + j
        random.Random(rs).shuffle(st.bag.tiles)
        st.bag.rng = random.Random(rs + 1)
        rng = random.Random(rs + 2)
        while not st.finished:
            pol = pol_me if st.current_player == me else pol_opp
            st.apply_action(_act(pol, st, rng))
        d_me = st.boards[me].score - own0
        d_opp = st.boards[1 - me].score - opp0
        w = st.winners()
        win = 1.0 if w == [me] else (0.0 if len(w) == 2 else -1.0)
        tot += (d_me - alpha * d_opp) / sigma + beta * win
    return tot / n
