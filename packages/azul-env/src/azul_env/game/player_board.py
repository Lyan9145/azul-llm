"""Pattern lines, wall tiling and scoring for one seat."""

import numpy as np
from numpy.typing import NDArray

from .action import FLOOR
from .tiles import COLORS, FLOOR_PENALTIES, WALL_PATTERN, WALL_SIZE, TileColor


class PlayerBoard:
    def __init__(self) -> None:
        self.pattern_lines: list[tuple[TileColor, int] | None] = [None] * WALL_SIZE
        self.wall = np.zeros((WALL_SIZE, WALL_SIZE), dtype=bool)
        self.floor_line: list[TileColor] = []
        self.score = 0

    def can_place_in_pattern_line(self, color: TileColor, row: int) -> bool:
        if color == TileColor.STARTING_PLAYER or self.wall[row, WALL_PATTERN[row].index(color)]:
            return False
        line = self.pattern_lines[row]
        return line is None or (line[0] == color and line[1] < row + 1)

    def place_tiles(self, color: TileColor, count: int, target: int) -> list[TileColor]:
        """Place a legal draft and return any tiles spilling past the floor."""
        if target != FLOOR:
            line = self.pattern_lines[target]
            previous = line[1] if line is not None else 0
            placed = min(count, target + 1 - previous)
            self.pattern_lines[target] = (color, previous + placed)
            count -= placed
        return self.add_to_floor([color] * count)

    def add_to_floor(self, tiles: list[TileColor]) -> list[TileColor]:
        spaces = len(FLOOR_PENALTIES) - len(self.floor_line)
        self.floor_line.extend(tiles[:spaces])
        return tiles[spaces:]

    def resolve_round(self) -> list[TileColor]:
        discarded = []
        for row, line in enumerate(self.pattern_lines):
            if line is None or line[1] != row + 1:
                continue
            color, count = line
            column = WALL_PATTERN[row].index(color)
            self.wall[row, column] = True
            self.score += self._placement_score(row, column)
            discarded.extend([color] * (count - 1))
            self.pattern_lines[row] = None

        penalty = sum(FLOOR_PENALTIES[:len(self.floor_line)])
        self.score = max(0, self.score - penalty)
        discarded.extend(tile for tile in self.floor_line if tile != TileColor.STARTING_PLAYER)
        self.floor_line.clear()
        return discarded

    def _placement_score(self, row: int, column: int) -> int:
        horizontal = self._connected_length(self.wall[row, :], column)
        vertical = self._connected_length(self.wall[:, column], row)
        if horizontal > 1 and vertical > 1:
            return horizontal + vertical
        return max(horizontal, vertical)

    @staticmethod
    def _connected_length(line: NDArray[np.bool_], index: int) -> int:
        left = right = index
        while left > 0 and line[left - 1]:
            left -= 1
        while right + 1 < len(line) and line[right + 1]:
            right += 1
        return right - left + 1

    def completed_rows(self) -> int:
        return int(self.wall.all(axis=1).sum())

    def end_game_bonus(self) -> int:
        columns = int(self.wall.all(axis=0).sum())
        color_sets = sum(
            all(self.wall[row, pattern.index(color)] for row, pattern in enumerate(WALL_PATTERN))
            for color in COLORS
        )
        return 2 * self.completed_rows() + 7 * columns + 10 * color_sets
