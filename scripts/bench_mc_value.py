"""Time mc_value per decision state (RL v3 baseline) and check that V correlates with outcomes."""
import pickle, random, sys, time
import numpy as np
from azul_env import AzulEnv
from agents.classical import make_agent
from training.rl.mc_value import mc_value

me_spec = sys.argv[1] if len(sys.argv) > 1 else "greedy"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
states = []
g = make_agent("greedy")
for seed in range(40):
    env = AzulEnv(); t = env.reset(seed); rng = random.Random(seed)
    while not t["terminated"]:
        if rng.random() < 0.15:
            states.append(pickle.dumps(env._state))
        a = g.act(t) if rng.random() < 0.7 else rng.choice(t["legal_action_ids"])
        t = env.step(a)
for opp in ("greedy", "g05", "random"):
    t0 = time.time()
    vals = [mc_value((s, me_spec, opp, n, i, 0.25, 0.1, 20.0)) for i, s in enumerate(states)]
    dt = (time.time() - t0) / len(states)
    print(f"me={me_spec} opp={opp} n={n}: {len(states)} states, {dt*1000:.0f} ms/state, V mean {np.mean(vals):.2f} std {np.std(vals):.2f}", flush=True)
