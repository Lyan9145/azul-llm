"""Cross-check the fast simulator (agents/sim.py) against AzulEnv, move by move."""

from random import Random
from unittest import TestCase

from azul_env import AzulEnv
from agents import sim
from agents.classical import make_agent


class TestSimMatchesEnv(TestCase):
    def _play(self, seed, policy):
        env = AzulEnv()
        turn = env.reset(seed)
        rng = Random(seed)
        n = 0
        while not turn["terminated"]:
            st = sim.from_turn(turn)
            self.assertEqual(sim.legal(st), turn["legal_action_ids"])
            self.assertEqual(st, sim.from_game_state(env._state))
            action = policy(turn, rng)
            pred = sim.step(st, action)
            nxt = env.step(action)
            if not nxt["terminated"] and nxt["observation"]["round_number"] == st.round_number:
                self.assertEqual(sim.from_turn(nxt)[:3], pred[:3])
                self.assertEqual(sim.from_turn(nxt).marker_holder, pred.marker_holder)
            else:
                self.assertTrue(sim.round_over(pred.sources))
                ends = sim.game_ends_after_round(pred.boards)
                self.assertEqual(ends, nxt["terminated"])
                for seat in range(2):
                    rows, score, _ = sim.settle(pred.boards[seat])
                    after = nxt["observation"]["boards"][seat]
                    self.assertEqual(tuple(rows), sim.board_from_obs(after).rows)
                    self.assertEqual(score + (sim.end_bonus(rows) if ends else 0), after["score"])
                    self.assertEqual(sim.projected_score(pred.boards[seat]),
                                     score + sim.end_bonus(rows))
            turn = nxt
            n += 1
        return n

    def test_random_games(self):
        for seed in range(40):
            self._play(seed, lambda t, r: r.choice(t["legal_action_ids"]))

    def test_greedy_games(self):
        agent = make_agent("greedy")
        for seed in range(100, 110):
            self._play(seed, lambda t, r: agent.act(t))

    def test_agents_return_legal_moves(self):
        env = AzulEnv()
        for spec in ("random", "greedy", "minimax2", "search:depth=3,top_k=6,alpha=0.5"):
            agent = make_agent(spec, seed=0)
            turn = env.reset(7)
            for _ in range(12):
                a = agent.act(turn)
                self.assertIn(a, turn["legal_action_ids"])
                turn = env.step(a)
