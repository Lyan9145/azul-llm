"""Stable action IDs for the five factories and the center."""

from dataclasses import dataclass

from .tiles import COLORS, FACTORY_COUNT, WALL_SIZE, TileColor


CENTER = -1
FLOOR = -1


@dataclass(frozen=True)
class Action:
    source_id: int
    tile_color: TileColor
    target_line: int


# An ID indexes this table. For each source and color the floor comes last.
ACTIONS = tuple(
    Action(source, color, target)
    for source in (CENTER, *range(FACTORY_COUNT))
    for color in COLORS
    for target in (*range(WALL_SIZE), FLOOR)
)
