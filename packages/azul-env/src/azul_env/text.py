"""Text interface for language-model players.

`render_prompt` turns a public observation into a compact board description written from the
mover's point of view ("You" / "Opponent"). `format_move` / `parse_move` convert between action IDs
and canonical move strings such as ``F3 yellow 2`` (take all yellow tiles from factory F3 and put
them on pattern line 2) or ``C red floor`` (take all red tiles from the center onto the floor).

Factories are numbered F1-F5 in text; they are F0-F4 (source index 1-5) in the action table.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

COLOR_NAMES = ("blue", "yellow", "red", "black", "white")
WALL_LETTERS = {"blue": "B", "yellow": "Y", "red": "R", "black": "K", "white": "W"}
SOURCE_NAMES = ("C", "F1", "F2", "F3", "F4", "F5")
TARGET_NAMES = ("1", "2", "3", "4", "5", "floor")
FLOOR_PENALTIES = (1, 1, 2, 2, 2, 3, 3)
N_ACTIONS = 180

HEADER = "Azul, 2 players. Wall letters: B=blue Y=yellow R=red K=black W=white."
MOVE_PROMPT = "Move:"

_MOVE_STRINGS = tuple(
    f"{SOURCE_NAMES[a // 30]} {COLOR_NAMES[(a % 30) // 6]} {TARGET_NAMES[a % 6]}" for a in range(N_ACTIONS)
)
_MOVE_IDS = {text: action_id for action_id, text in enumerate(_MOVE_STRINGS)}
_MOVE_RE = re.compile(r"\s*(C|F[1-5])\s+(blue|yellow|red|black|white)\s+([1-5]|floor)\b", re.IGNORECASE)


def format_move(action_id: int) -> str:
    """Canonical move string for an action ID, e.g. 31 -> 'F1 blue 2'."""
    return _MOVE_STRINGS[action_id]


def all_move_strings() -> tuple[str, ...]:
    return _MOVE_STRINGS


def parse_move(text: str) -> int | None:
    """Parse the first move in `text`; return its action ID or None if it is not a move."""
    match = _MOVE_RE.match(text)
    if match is None:
        return None
    source, color, target = match.groups()
    return _MOVE_IDS[f"{source.upper()} {color.lower()} {target.lower()}"]


def _counts(tiles: Mapping[str, int]) -> str:
    parts = [f"{tiles[c]} {c}" for c in COLOR_NAMES if tiles[c]]
    return ", ".join(parts) if parts else "empty"


def _board_lines(board: Mapping[str, Any], name: str) -> list[str]:
    floor = board["floor"]
    n_floor = len(floor)
    penalty = sum(FLOOR_PENALTIES[:n_floor])
    marker = "first-player token, " if "starting_player" in floor else ""
    n_tiles = n_floor - (1 if marker else 0)
    lines = [f"{name}: score {board['score']}, floor {marker}{n_tiles} tiles (-{penalty})"]
    for row, (line, wall_row) in enumerate(zip(board["pattern_lines"], board["wall"])):
        cap = row + 1
        content = f"{line['color']} {line['count']}/{cap}" if line["color"] else f"empty 0/{cap}"
        cells = " ".join(WALL_LETTERS[c] if c else "." for c in wall_row)
        lines.append(f" {cap}: {content} | {cells}")
    return lines


def render_legal(legal_action_ids) -> str:
    """Compact legal-move block: one line per (source, colour) with its legal destinations,
    e.g. 'F1 blue: 1 3 floor'. Destinations depend only on the colour, so it stays short."""
    groups: dict[tuple[int, int], list[str]] = {}
    for a in sorted(legal_action_ids):
        groups.setdefault((a // 30, (a % 30) // 6), []).append(TARGET_NAMES[a % 6])
    lines = [f"{SOURCE_NAMES[s]} {COLOR_NAMES[c]}: {' '.join(t)}" for (s, c), t in groups.items()]
    return "\n".join(["Legal moves:"] + lines)


def with_legal(prompt: str, legal_action_ids) -> str:
    """Insert the legal-move block before the trailing 'Move:' of a rendered prompt."""
    assert prompt.endswith(MOVE_PROMPT)
    return prompt[: -len(MOVE_PROMPT)] + render_legal(legal_action_ids) + "\n" + MOVE_PROMPT


def render_prompt(observation: Mapping[str, Any], seat: int, legal_action_ids=None) -> str:
    """Board description for `seat`, ending with 'Move:' (the completion is ' <move>\\n').
    With `legal_action_ids`, a legal-move block (`render_legal`) is inserted before 'Move:'."""
    marker = observation["first_player_marker"]
    out = [HEADER, f"Round {observation['round_number']}. You are to move.", "Factories:"]
    for index, factory in enumerate(observation["factories"]):
        out.append(f"F{index + 1}: {_counts(factory)}")
    center = _counts(observation["center"])
    if marker == "center":
        center = "first-player token" if center == "empty" else f"{center}, first-player token"
    out.append(f"Center: {center}")
    boards = observation["boards"]
    out += _board_lines(boards[seat], "You")
    out += _board_lines(boards[1 - seat], "Opponent")
    if legal_action_ids is not None:
        out.append(render_legal(legal_action_ids))
    out.append(MOVE_PROMPT)
    return "\n".join(out)


def completion_text(action_id: int) -> str:
    """Training target that follows the prompt: leading space, move, newline."""
    return f" {format_move(action_id)}\n"
