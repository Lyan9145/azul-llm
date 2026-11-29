"""Fast within-round Azul simulator used by the classical agents (teacher, opponents).

Pure Python with small ints and tuples, no numpy and no deep copies. The rules mirror
`azul_env.game` for everything that happens inside one round: legal moves, taking tiles,
overflow to the floor, the first-player token, and round-end settlement (wall tiling,
floor penalty, end-game bonus). Bag draws are not modelled because search stops at the
end of the round. `tests/test_sim.py` cross-checks it against AzulEnv move by move.

Layout
  sources : tuple of 6 tuples of 5 counts (index 0 = center, 1..5 = F0..F4), colors in env order
  board   : (rows, lines, floor, score)
            rows  = tuple of 5 wall-row bitmasks (bit = column)
            lines = tuple of 5 (color, count); color = -1 when empty
            floor = number of floor slots used (0..7, includes the first-player token)
"""

from __future__ import annotations

from typing import NamedTuple

FLOOR_PENALTY_CUM = (0, 1, 2, 4, 6, 8, 11, 14)  # penalty for 0..7 floor slots
N_COLORS = 5
FLOOR = 5  # target index for the floor


def wall_col(row: int, color: int) -> int:
    """Column of `color` in wall `row` (env WALL_PATTERN: COLORS[(col - row) % 5])."""
    return (row + color) % 5


# RUN[mask][i]: length of the contiguous run of set bits through bit i (bit i assumed set).
RUN = [[0] * 5 for _ in range(32)]
for _mask in range(32):
    for _i in range(5):
        m = _mask | (1 << _i)
        lo = hi = _i
        while lo > 0 and m >> (lo - 1) & 1:
            lo -= 1
        while hi < 4 and m >> (hi + 1) & 1:
            hi += 1
        RUN[_mask][_i] = hi - lo + 1
POPCOUNT = [bin(m).count("1") for m in range(32)]


class Board(NamedTuple):
    rows: tuple
    lines: tuple
    floor: int
    score: int


def placement_points(rows: list, row: int, col: int) -> int:
    """Points for placing a tile at (row, col) given wall `rows` (tile not yet set)."""
    h = RUN[rows[row]][col]
    colmask = 0
    for r in range(5):
        if rows[r] >> col & 1:
            colmask |= 1 << r
    v = RUN[colmask][row]
    if h > 1 and v > 1:
        return h + v
    return h if h > v else v


def end_bonus(rows) -> int:
    bonus = 0
    for r in range(5):
        if rows[r] == 31:
            bonus += 2
    for c in range(5):
        if all(rows[r] >> c & 1 for r in range(5)):
            bonus += 7
    for color in range(5):
        if all(rows[r] >> wall_col(r, color) & 1 for r in range(5)):
            bonus += 10
    return bonus


def settle(board: Board) -> tuple[list, int, int]:
    """Round-end resolution: returns (new_rows, new_score_before_bonus, points_gained_on_wall)."""
    rows = list(board.rows)
    gained = 0
    for r in range(5):
        color, count = board.lines[r]
        if color >= 0 and count == r + 1:
            col = wall_col(r, color)
            gained += placement_points(rows, r, col)
            rows[r] |= 1 << col
    score = board.score + gained - FLOOR_PENALTY_CUM[board.floor]
    return rows, (score if score > 0 else 0), gained


def projected_score(board: Board) -> int:
    """'Heuristic 0': settle full lines, apply the floor, add end-game bonuses."""
    rows, score, _ = settle(board)
    return score + end_bonus(rows)


def game_ends_after_round(boards) -> bool:
    for b in boards:
        rows, _, _ = settle(b)
        if any(r == 31 for r in rows):
            return True
    return False


# ---------------------------------------------------------------- moves
def legal_moves(sources, board: Board) -> list[int]:
    """Legal action IDs in ascending order (same as GameState.legal_action_ids)."""
    out = []
    rows, lines = board.rows, board.lines
    for s in range(6):
        src = sources[s]
        for color in range(5):
            if not src[color]:
                continue
            base = 30 * s + 6 * color
            for t in range(5):
                lc, ln = lines[t]
                if rows[t] >> wall_col(t, color) & 1:
                    continue
                if lc == -1 or (lc == color and ln < t + 1):
                    out.append(base + t)
            out.append(base + FLOOR)
    return out


def apply_move(sources, marker_in_center: bool, board: Board, action: int):
    """Apply `action` for the mover. Returns (sources, marker_in_center, board, took_marker)."""
    s, rem = divmod(action, 30)
    color, target = divmod(rem, 6)
    src = sources[s]
    n = src[color]
    took_marker = False
    if s == 0:
        center = list(src)
        center[color] = 0
        new_sources = (tuple(center),) + tuple(sources[1:])
        if marker_in_center:
            took_marker = True
            marker_in_center = False
    else:
        center = list(sources[0])
        for c in range(5):
            if c != color:
                center[c] += src[c]
        new_sources = list(sources)
        new_sources[0] = tuple(center)
        new_sources[s] = (0, 0, 0, 0, 0)
        new_sources = tuple(new_sources)
    floor = board.floor + (1 if took_marker else 0)
    lines = board.lines
    if target != FLOOR:
        lc, ln = lines[target]
        placed = min(n, target + 1 - ln)
        lines = lines[:target] + ((color, ln + placed),) + lines[target + 1:]
        n -= placed
    floor = min(7, floor + n)
    return new_sources, marker_in_center, Board(board.rows, lines, floor, board.score), took_marker


def round_over(sources) -> bool:
    return not any(any(src) for src in sources)


# ---------------------------------------------------------------- conversion from the env
_COLOR_INDEX = {"blue": 0, "yellow": 1, "red": 2, "black": 3, "white": 4}


def board_from_state(pb) -> Board:
    """From azul_env.game.player_board.PlayerBoard."""
    rows = tuple(sum(1 << c for c in range(5) if pb.wall[r, c]) for r in range(5))
    lines = tuple((-1, 0) if ln is None else (_COLOR_INDEX[ln[0].value], ln[1]) for ln in pb.pattern_lines)
    return Board(rows, lines, len(pb.floor_line), pb.score)


def sources_from_state(state) -> tuple:
    def counts(tiles):
        c = [0] * 5
        for t in tiles:
            c[_COLOR_INDEX[t.value]] += 1
        return tuple(c)

    return (counts(state.center),) + tuple(counts(f) for f in state.factories)


def board_from_obs(b) -> Board:
    """From an observation board dict (public snapshot)."""
    rows = tuple(sum(1 << c for c, cell in enumerate(row) if cell) for row in b["wall"])
    lines = tuple((-1, 0) if ln["color"] is None else (_COLOR_INDEX[ln["color"]], ln["count"])
                  for ln in b["pattern_lines"])
    return Board(rows, lines, len(b["floor"]), b["score"])


def sources_from_obs(obs) -> tuple:
    colors = ("blue", "yellow", "red", "black", "white")
    return (tuple(obs["center"][c] for c in colors),) + tuple(
        tuple(f[c] for c in colors) for f in obs["factories"])


class SimState(NamedTuple):
    sources: tuple
    marker_in_center: bool
    boards: tuple  # (board seat 0, board seat 1)
    to_move: int
    round_number: int
    marker_holder: int | None  # seat that took the first-player token this round


def from_turn(turn) -> SimState:
    obs = turn["observation"]
    marker = obs["first_player_marker"]
    return SimState(
        sources_from_obs(obs), marker == "center",
        (board_from_obs(obs["boards"][0]), board_from_obs(obs["boards"][1])),
        turn["current_player"], obs["round_number"], None if marker == "center" else int(marker))


def from_game_state(state) -> SimState:
    return SimState(
        sources_from_state(state), state.marker_in_center,
        (board_from_state(state.boards[0]), board_from_state(state.boards[1])),
        state.current_player, state.round_number,
        None if state.marker_in_center else state.next_starting_player)


def legal(st: SimState) -> list[int]:
    return legal_moves(st.sources, st.boards[st.to_move])


def step(st: SimState, action: int) -> SimState:
    """Apply a move within the round; the other player moves next (env alternates within a round)."""
    seat = st.to_move
    sources, mic, board, took = apply_move(st.sources, st.marker_in_center, st.boards[seat], action)
    boards = (board, st.boards[1]) if seat == 0 else (st.boards[0], board)
    return SimState(sources, mic, boards, 1 - seat, st.round_number, seat if took else st.marker_holder)
