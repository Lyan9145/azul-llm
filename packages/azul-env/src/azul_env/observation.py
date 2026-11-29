"""Public, JSON-serializable snapshots in fixed seat order."""

from typing import Literal, TypedDict

from .game.player_board import PlayerBoard
from .game.state import GameState
from .game.tiles import COLORS, WALL_PATTERN, TileColor


class PatternLine(TypedDict):
    color: str | None
    count: int


class BoardView(TypedDict):
    pattern_lines: list[PatternLine]
    wall: list[list[str | None]]
    floor: list[str]
    score: int


class Observation(TypedDict):
    round_number: int
    factories: list[dict[str, int]]
    center: dict[str, int]
    first_player_marker: Literal["center"] | int
    boards: list[BoardView]


class GameResult(TypedDict):
    scores: list[int]
    winners: list[int]


class Turn(TypedDict):
    current_player: int | None
    observation: Observation
    legal_action_ids: list[int]
    terminated: bool
    result: GameResult | None


def _color_counts(tiles: list[TileColor]) -> dict[str, int]:
    return {color.value: tiles.count(color) for color in COLORS}


def _board_view(board: PlayerBoard) -> BoardView:
    return BoardView(
        pattern_lines=[
            PatternLine(color=line[0].value, count=line[1]) if line is not None
            else PatternLine(color=None, count=0)
            for line in board.pattern_lines
        ],
        wall=[
            [color.value if board.wall[row, col] else None for col, color in enumerate(pattern)]
            for row, pattern in enumerate(WALL_PATTERN)
        ],
        floor=[tile.value for tile in board.floor_line],
        score=board.score,
    )


def build_turn(state: GameState) -> Turn:
    result = None
    if state.finished:
        result = GameResult(scores=[board.score for board in state.boards], winners=state.winners())
    return Turn(
        current_player=None if state.finished else state.current_player,
        observation=Observation(
            round_number=state.round_number,
            factories=[_color_counts(factory) for factory in state.factories],
            center=_color_counts(state.center),
            first_player_marker="center" if state.marker_in_center else state.next_starting_player,
            boards=[_board_view(board) for board in state.boards],
        ),
        legal_action_ids=state.legal_action_ids(),
        terminated=state.finished,
        result=result,
    )
