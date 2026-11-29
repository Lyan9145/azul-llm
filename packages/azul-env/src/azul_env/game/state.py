"""Two-seat drafting, round transitions and the final result."""

from numbers import Integral

from .action import ACTIONS, CENTER, FLOOR, Action
from .player_board import PlayerBoard
from .tiles import COLORS, FACTORY_COUNT, FACTORY_SIZE, TileBag, TileColor


class GameState:
    def __init__(self, seed: int | None) -> None:
        self.bag = TileBag(seed)
        self.discard: list[TileColor] = []
        self.boards = [PlayerBoard(), PlayerBoard()]
        self.center: list[TileColor] = []  # Colored tiles only. The marker has its own owner.
        self.round_number = 0
        self.next_starting_player = 0
        self.finished = False
        self._start_round()

    def _start_round(self) -> None:
        self.round_number += 1
        self.current_player = self.next_starting_player
        self.marker_in_center = True
        self.factories = [
            sorted(self.bag.draw(FACTORY_SIZE, self.discard), key=COLORS.index)
            for _ in range(FACTORY_COUNT)
        ]

    def _source(self, action: Action) -> list[TileColor]:
        return self.center if action.source_id == CENTER else self.factories[action.source_id]

    def _is_legal(self, action: Action) -> bool:
        if action.tile_color not in self._source(action):
            return False
        board = self.boards[self.current_player]
        return action.target_line == FLOOR or board.can_place_in_pattern_line(
            action.tile_color, action.target_line
        )

    def legal_action_ids(self) -> list[int]:
        if self.finished:
            return []
        return [index for index, action in enumerate(ACTIONS) if self._is_legal(action)]

    def apply_action(self, action_id: int) -> None:
        if self.finished:
            raise RuntimeError("Game has ended. Call reset() to start another game.")
        if isinstance(action_id, bool) or not isinstance(action_id, Integral):
            raise TypeError("action_id must be an integer")
        if not 0 <= action_id < len(ACTIONS):
            raise ValueError(f"action_id must be between 0 and {len(ACTIONS) - 1}")
        action = ACTIONS[action_id]
        if not self._is_legal(action):
            raise ValueError(f"Action {action_id} is illegal for seat {self.current_player}")

        board = self.boards[self.current_player]
        source = self._source(action)
        count = source.count(action.tile_color)
        remaining = [tile for tile in source if tile != action.tile_color]
        if action.source_id == CENTER:
            self.center = remaining
            if self.marker_in_center:
                self.marker_in_center = False
                self.next_starting_player = self.current_player
                # A full floor still grants the next start. The marker never enters the discard.
                board.add_to_floor([TileColor.STARTING_PLAYER])
        else:
            self.center.extend(remaining)
            source.clear()
        self.discard.extend(board.place_tiles(action.tile_color, count, action.target_line))

        if self.center or any(self.factories):
            self.current_player = 1 - self.current_player
            return

        for player in self.boards:
            self.discard.extend(player.resolve_round())
        self.finished = any(player.completed_rows() for player in self.boards)
        if self.finished:
            for player in self.boards:
                player.score += player.end_game_bonus()
        else:
            self._start_round()

    def winners(self) -> list[int]:
        if not self.finished:
            return []
        ranks = [(player.score, player.completed_rows()) for player in self.boards]
        best = max(ranks)
        return [seat for seat, rank in enumerate(ranks) if rank == best]
