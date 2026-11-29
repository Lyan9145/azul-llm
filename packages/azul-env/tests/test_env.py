import json
from random import Random
from unittest import TestCase

from azul_env import AzulEnv


class TestAzulEnv(TestCase):
    def test_seed_36_action_31(self):
        env = AzulEnv()
        opening = env.reset(seed=36)
        colors = ["blue", "yellow", "red", "black", "white"]
        factories = opening["observation"]["factories"]
        self.assertEqual(
            [[factory[color] for color in colors] for factory in factories],
            [[2, 1, 1, 0, 0], [2, 0, 0, 1, 1], [0, 3, 0, 0, 1], [0, 0, 2, 1, 1], [1, 0, 1, 2, 0]],
        )
        self.assertEqual(opening["current_player"], 0)
        ids = opening["legal_action_ids"]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(len(ids), 84)
        self.assertIn(31, ids)

        turn = env.step(31)
        board = turn["observation"]
        self.assertEqual(board["factories"][0], dict.fromkeys(colors, 0))
        self.assertEqual(board["factories"][1:], factories[1:])
        self.assertEqual(board["center"], dict.fromkeys(colors, 0) | {"yellow": 1, "red": 1})
        self.assertEqual(board["first_player_marker"], "center")
        self.assertEqual(board["boards"][0]["pattern_lines"][1], {"color": "blue", "count": 2})
        for player in board["boards"]:
            self.assertEqual(player["wall"], [[None] * 5 for _ in range(5)])
            self.assertEqual(player["score"], 0)
        self.assertEqual(turn["current_player"], 1)
        self.assertFalse(turn["terminated"])
        self.assertIsNone(turn["result"])
        self.assertNotIn(31, turn["legal_action_ids"])

        # Seat 1 takes the yellow from the center directly to the floor.
        following = env.step(11)["observation"]
        self.assertEqual(following["first_player_marker"], 1)
        self.assertEqual(following["boards"][1]["floor"], ["starting_player", "yellow"])

    def test_invalid_actions_and_edited_snapshots_do_not_advance_the_game(self):
        env = AzulEnv()
        with self.assertRaises(RuntimeError):
            env.step(31)
        opening = env.reset(36)
        opening["legal_action_ids"].append(0)
        opening["observation"]["boards"][0]["score"] = 1000
        opening["observation"]["factories"][0].clear()
        for action in (-1, 180, 0):
            with self.subTest(action=action), self.assertRaises(ValueError):
                env.step(action)
        for action in (True, 31.0, "31"):
            with self.subTest(action=action), self.assertRaises(TypeError):
                env.step(action)

        other = AzulEnv()
        other.reset(36)
        self.assertEqual(env.step(31), other.step(31))
        with self.assertRaises(ValueError):
            env.step(31)  # F0 is now empty.
        self.assertEqual(env.step(11), other.step(11))

    def test_two_random_players_and_full_replay(self):
        env = AzulEnv()
        turn = env.reset(36)
        seats = (Random(0), Random(1))
        history = []
        while not turn["terminated"]:
            self.assertLess(len(history), 500, "random game did not finish")
            legal = turn["legal_action_ids"]
            self.assertTrue(legal)
            self.assertEqual(legal, sorted(set(legal)))
            action = seats[turn["current_player"]].choice(legal)
            turn = env.step(action)
            history.append((action, turn))

        self.assertEqual(len(history), 62)
        self.assertEqual(turn["observation"]["round_number"], 6)
        self.assertEqual(turn["result"], {"scores": [0, 6], "winners": [1]})
        self.assertEqual(turn["legal_action_ids"], [])
        self.assertIsNone(turn["current_player"])
        self.assertEqual(json.loads(json.dumps(turn)), turn)
        with self.assertRaises(RuntimeError):
            env.step(31)
        env.reset(36)
        for action, expected in history:
            self.assertEqual(env.step(action), expected)
