"""Tiles, the printed wall and seeded draws for two-player Azul."""

from enum import Enum
from random import Random


class TileColor(Enum):
    BLUE = "blue"
    YELLOW = "yellow"
    RED = "red"
    BLACK = "black"
    WHITE = "white"
    STARTING_PLAYER = "starting_player"


# This order is used both for the initial bag and for action IDs.
COLORS = (TileColor.BLUE, TileColor.YELLOW, TileColor.RED, TileColor.BLACK, TileColor.WHITE)
FACTORY_COUNT = 5
FACTORY_SIZE = 4
TILES_PER_COLOR = 20
WALL_SIZE = 5
FLOOR_PENALTIES = (1, 1, 2, 2, 2, 3, 3)

# On the printed wall each successive row shifts the colors one cell right.
WALL_PATTERN = tuple(
    tuple(COLORS[(column - row) % WALL_SIZE] for column in range(WALL_SIZE))
    for row in range(WALL_SIZE)
)


class TileBag:
    def __init__(self, seed: int | None) -> None:
        self.rng = Random(seed)
        self.tiles = [color for color in COLORS for _ in range(TILES_PER_COLOR)]
        self.rng.shuffle(self.tiles)

    def draw(self, count: int, discard: list[TileColor]) -> list[TileColor]:
        """Draw from the end of the shuffled bag, refilling mid-factory if needed."""
        drawn = []
        for _ in range(count):
            if not self.tiles:
                if not discard:
                    break
                self.tiles.extend(discard)
                discard.clear()
                self.rng.shuffle(self.tiles)
            drawn.append(self.tiles.pop())
        return drawn
