from unittest import TestCase

from azul_env.game.action import FLOOR
from azul_env.game.player_board import PlayerBoard
from azul_env.game.state import GameState
from azul_env.game.tiles import WALL_PATTERN, TileBag, TileColor


BLUE, YELLOW, RED = TileColor.BLUE, TileColor.YELLOW, TileColor.RED
WHITE, MARKER = TileColor.WHITE, TileColor.STARTING_PLAYER


class TestGameRules(TestCase):
    def test_line_restrictions_overflow_and_floor_limit(self):
        board = PlayerBoard()
        self.assertFalse(board.can_place_in_pattern_line(MARKER, 0))
        board.place_tiles(BLUE, 1, 1)
        self.assertTrue(board.can_place_in_pattern_line(BLUE, 1))
        self.assertFalse(board.can_place_in_pattern_line(RED, 1))
        board.place_tiles(BLUE, 3, 1)
        self.assertFalse(board.can_place_in_pattern_line(BLUE, 1))
        self.assertEqual(board.floor_line, [BLUE, BLUE])
        self.assertEqual(board.place_tiles(RED, 7, FLOOR), [RED, RED])
        self.assertEqual(len(board.floor_line), 7)
        board.resolve_round()
        self.assertEqual(board.score, 0)
        self.assertFalse(board.can_place_in_pattern_line(BLUE, 1))
        self.assertTrue(board.can_place_in_pattern_line(RED, 1))

    def test_top_down_scoring_and_incomplete_line_persists(self):
        board = PlayerBoard()
        board.wall[0, 0] = board.wall[1, 0] = board.wall[1, 2] = board.wall[2, 1] = True
        board.place_tiles(YELLOW, 1, 0)
        board.place_tiles(BLUE, 2, 1)
        board.place_tiles(RED, 2, 4)
        board.add_to_floor([MARKER, YELLOW])
        self.assertEqual(board.resolve_round(), [BLUE, YELLOW])
        # First placement scores 2, second creates a cross scoring 3 + 3, floor costs 2.
        self.assertEqual(board.score, 6)
        self.assertEqual(board.pattern_lines, [None, None, None, None, (RED, 2)])
        self.assertEqual(board.floor_line, [])

    def test_marker_claimed_on_a_full_floor_still_grants_next_start(self):
        state = GameState(36)
        state.factories = [[], [], [], [], []]
        state.center = [BLUE]
        state.current_player = 1
        state.boards[1].floor_line = [RED] * 7
        state.apply_action(0)
        self.assertEqual((state.round_number, state.current_player), (2, 1))
        self.assertTrue(state.marker_in_center)
        self.assertNotIn(MARKER, state.discard)
        self.assertEqual(state.boards[1].score, 0)

    def test_round_with_no_center_draft_keeps_previous_starter(self):
        state = GameState(36)
        state.factories = [[BLUE], [], [], [], []]
        state.current_player = 1
        state.apply_action(31)
        self.assertEqual((state.round_number, state.current_player), (2, 0))
        self.assertTrue(state.legal_action_ids())

    def test_bag_refills_mid_factory_and_allows_partial_draw(self):
        bag = TileBag(36)
        bag.tiles = [BLUE]
        discard = [YELLOW, RED]
        drawn = bag.draw(4, discard)
        self.assertEqual(drawn[0], BLUE)
        self.assertCountEqual(drawn, [BLUE, YELLOW, RED])
        self.assertEqual(discard, [])
        self.assertEqual(bag.draw(4, discard), [])

    def test_end_game_row_column_and_color_bonuses(self):
        board = PlayerBoard()
        board.wall[0, :] = True
        board.wall[:, 0] = True
        for row, pattern in enumerate(WALL_PATTERN):
            board.wall[row, pattern.index(YELLOW)] = True
        self.assertEqual(board.end_game_bonus(), 2 + 7 + 10)

    def test_both_boards_finish_tiling_before_winner_and_tiebreak(self):
        state = GameState(36)
        self.assertEqual(state.winners(), [])
        state.factories = [[WHITE], [], [], [], []]
        for board in state.boards:
            board.wall[0, :4] = True
        state.boards[1].pattern_lines[0] = (WHITE, 1)
        state.apply_action(54)  # F0, white, first pattern line
        self.assertTrue(state.finished)
        self.assertEqual([board.score for board in state.boards], [7, 7])
        self.assertEqual(state.winners(), [0, 1])
        self.assertEqual(state.legal_action_ids(), [])

        state.boards[1].wall[1, :] = True
        self.assertEqual(state.winners(), [1])
        state.boards[0].score += 1
        self.assertEqual(state.winners(), [0])
