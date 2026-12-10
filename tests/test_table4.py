import json
import os
import tempfile
import unittest

from evaluation.table4 import build_table4


def _write_games(path: str, scores_per_game: list[tuple[int, int, int, int, list[int], int]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": {"b": "teacher"}}) + "\n")
        for seed, seat_a, own, opp, illegal, rounds in scores_per_game:
            scores = [own, opp] if seat_a == 0 else [opp, own]
            if own > opp:
                winners = [seat_a]
            elif opp > own:
                winners = [1 - seat_a]
            else:
                winners = [0, 1]
            movers = [0, 1] * 10  # 10 moves by seat A
            rec = {
                "seed": seed,
                "seat_of_a": seat_a,
                "actions": list(range(len(movers))),
                "movers": movers,
                "illegal": illegal,
                "raw": [],
                "scores": scores,
                "winners": winners,
                "rounds": rounds,
            }
            f.write(json.dumps(rec) + "\n")


class TestTable4(unittest.TestCase):
    def test_build_table4_from_two_seat_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            no_list = os.path.join(tmp, "no_list")
            legal_list = os.path.join(tmp, "legal_list")

            def make_records(own: int, opp: int, illegal_first_game: list[int]) -> list[tuple]:
                out = []
                for seed in range(10500, 10510):
                    for seat in (0, 1):
                        ill = illegal_first_game if (seed == 10500 and seat == 0) else []
                        out.append((seed, seat, own, opp, ill, 5))
                return out

            _write_games(os.path.join(no_list, "games_raw_teacher.jsonl"), make_records(60, 50, [0]))
            _write_games(os.path.join(no_list, "games_constrained_teacher.jsonl"), make_records(62, 50, []))
            _write_games(os.path.join(legal_list, "games_raw_teacher.jsonl"), make_records(40, 55, [0, 2, 4]))
            _write_games(os.path.join(legal_list, "games_constrained_teacher.jsonl"), make_records(58, 52, []))

            rows, md = build_table4(no_list, legal_list, opponent="teacher")
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["games"] for r in rows], [20, 20, 20, 20])
            self.assertEqual([r["seeds"] for r in rows], [10, 10, 10, 10])
            self.assertAlmostEqual(rows[0]["score_a"], 60.0)
            self.assertAlmostEqual(rows[0]["illegal_rate"], 1 / 200)
            self.assertAlmostEqual(rows[1]["win_a"], 1.0)
            self.assertAlmostEqual(rows[2]["win_a"], 0.0)
            self.assertAlmostEqual(rows[2]["illegal_rate"], 3 / 200)
            self.assertIn("| No legal list | raw | 20 (10x2) |", md)
            self.assertIn("| Legal list | constrained | 20 (10x2) |", md)


if __name__ == "__main__":
    unittest.main()
