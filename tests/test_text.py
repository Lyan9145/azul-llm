from random import Random
from unittest import TestCase

from azul_env import AzulEnv
from azul_env.game.action import ACTIONS, CENTER, FLOOR
from azul_env.text import completion_text, format_move, parse_move, render_prompt, with_legal, COLOR_NAMES


class TestText(TestCase):
    def test_round_trip_all_actions(self):
        for a, action in enumerate(ACTIONS):
            text = format_move(a)
            self.assertEqual(parse_move(text), a)
            self.assertEqual(parse_move(completion_text(a)), a)
            src, color, tgt = text.split()
            self.assertEqual(src, "C" if action.source_id == CENTER else f"F{action.source_id + 1}")
            self.assertEqual(color, action.tile_color.value)
            self.assertEqual(tgt, "floor" if action.target_line == FLOOR else str(action.target_line + 1))

    def test_parse_rejects_garbage(self):
        for s in ("", "F6 red 2", "F1 green 2", "take red", "F1 red 6", "F1 red 22x"):
            self.assertIsNone(parse_move(s), s)
        self.assertEqual(parse_move("  F1 blue 2 because"), 31)

    def test_render_random_states(self):
        env = AzulEnv()
        rng = Random(0)
        for seed in range(20):
            turn = env.reset(seed)
            while not turn["terminated"]:
                text = render_prompt(turn["observation"], turn["current_player"])
                self.assertTrue(text.endswith("Move:"))
                self.assertEqual(text.count("|"), 10)
                turn = env.step(rng.choice(turn["legal_action_ids"]))

    def test_legal_block_round_trips(self):
        """Every line 'SRC colour: t1 t2 ...' expands to exactly the legal action set."""
        env = AzulEnv()
        rng = Random(1)
        for seed in range(10):
            turn = env.reset(seed)
            while not turn["terminated"]:
                obs, seat, legal = turn["observation"], turn["current_player"], turn["legal_action_ids"]
                plain = render_prompt(obs, seat)
                text = render_prompt(obs, seat, legal)
                self.assertEqual(text, with_legal(plain, legal))
                block = text.split("Legal moves:\n")[1].removesuffix("\nMove:")
                listed = set()
                for line in block.split("\n"):
                    head, targets = line.split(": ")
                    listed |= {parse_move(f"{head} {t}") for t in targets.split()}
                self.assertEqual(listed, set(legal))
                turn = env.step(rng.choice(legal))
