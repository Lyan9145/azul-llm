"""Turn-by-turn public API for a two-player game."""

from .game.state import GameState
from .observation import Turn, build_turn


class AzulEnv:
    def __init__(self) -> None:
        self._state: GameState | None = None

    def reset(self, seed: int | None = None) -> Turn:
        """Start a fresh game with seat 0 and return its first decision."""
        self._state = GameState(seed)
        return build_turn(self._state)

    def step(self, action_id: int) -> Turn:
        """Apply one draft, including round-end scoring when it takes the last tiles."""
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        self._state.apply_action(action_id)
        return build_turn(self._state)
