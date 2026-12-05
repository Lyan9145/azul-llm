"""Classical Azul players built on the fast simulator: random, greedy, and depth-limited search.

Every agent exposes `act(turn) -> action_id`, where `turn` is the dict returned by AzulEnv.
`SearchAgent` is the teacher. It searches to a fixed depth inside the current round (Azul is
deterministic with perfect information until the round ends) and scores leaves with
  U(board)  = projected score (settle full lines, floor penalty, end-game bonus)
            + w_partial * sum over incomplete lines of fill_ratio * points that tile would score now
            + w_marker if the board holds the first-player token (not in the final round)
  value     = U(me) - alpha * U(opponent)
alpha = 1 gives a zero-sum (win-oriented) player; smaller alpha favours its own points.
"""

from __future__ import annotations

from random import Random

from . import sim
from .sim import SimState


class Evaluator:
    def __init__(self, alpha: float = 0.5, w_partial: float = 1.0, w_marker: float = 1.0):
        self.alpha = alpha
        self.w_partial = w_partial
        self.w_marker = w_marker

    def utility(self, board: sim.Board, final_round: bool, has_marker: bool) -> float:
        rows, score, _ = sim.settle(board)
        u = score + sim.end_bonus(rows)
        if final_round:
            return u
        if self.w_partial:
            for r in range(5):
                color, count = board.lines[r]
                if color >= 0 and count < r + 1:
                    col = (r + color) % 5  # sim.wall_col(r, color)
                    u += self.w_partial * count / (r + 1) * sim.placement_points(rows, r, col)
        if has_marker:
            u += self.w_marker
        return u

    def value(self, st: SimState, seat: int, final_round: bool) -> float:
        me = self.utility(st.boards[seat], final_round, st.marker_holder == seat)
        if self.alpha == 0:
            return me
        opp = self.utility(st.boards[1 - seat], final_round, st.marker_holder == 1 - seat)
        return me - self.alpha * opp

    def child_values(self, st: SimState, seat: int, final_round: bool) -> list[tuple[float, int, SimState]]:
        """[(value(child, seat), action, child)] over the legal moves of `st`, in legal-move order.

        Same numbers as calling `value` on every child, but the utility of the board that does not
        move is computed once: the mover changes only its own board, and the first-player token can
        only go to the mover, so the other board and its token flag are identical in every child."""
        mover = st.to_move
        other = 1 - mover
        out = []
        if mover == seat:  # value = U(child's own board) - alpha * U(other board, constant)
            off = (self.alpha * self.utility(st.boards[other], final_round, st.marker_holder == other)
                   if self.alpha != 0 else None)
            for a in sim.legal(st):
                c = sim.step(st, a)
                me = self.utility(c.boards[seat], final_round, c.marker_holder == seat)
                out.append((me if off is None else me - off, a, c))
        else:  # seat == other: value = U(seat's board, constant) - alpha * U(child's mover board)
            me = self.utility(st.boards[seat], final_round, st.marker_holder == seat)
            for a in sim.legal(st):
                c = sim.step(st, a)
                if self.alpha == 0:
                    out.append((me, a, c))
                else:
                    out.append((me - self.alpha * self.utility(c.boards[mover], final_round, c.marker_holder == mover),
                                a, c))
        return out


class EndAwareEvaluator(Evaluator):
    """Evaluator that delays the game end: -P if the evaluated seat's own wall would hold a full
    row after settling, in a round before R (research/PLAN2.md step 2; only sensible against
    opponents that cannot end the game themselves). Overrides both `value` and `child_values`,
    since the search orders and scores leaves through either."""

    def __init__(self, R: int = 7, P: float = 30.0, **kw):
        super().__init__(**kw)
        self.R, self.P = R, P

    def _pen(self, board: sim.Board, round_number: int) -> float:
        if round_number >= self.R:
            return 0.0
        rows, _, _ = sim.settle(board)
        return self.P if 31 in rows else 0.0

    def value(self, st: SimState, seat: int, final_round: bool) -> float:
        return super().value(st, seat, final_round) - self._pen(st.boards[seat], st.round_number)

    def child_values(self, st: SimState, seat: int, final_round: bool):
        return [(v - self._pen(c.boards[seat], c.round_number), a, c)
                for v, a, c in super().child_values(st, seat, final_round)]


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = Random(seed)

    def act(self, turn) -> int:
        return self.rng.choice(turn["legal_action_ids"])


class SearchAgent:
    """Depth-limited search inside the current round.

    depth=1 is greedy. At opponent nodes the opponent is modelled as `paranoid` (minimises our
    value) or as `greedy` (plays its own best 1-ply move). `top_k` limits branching after
    ordering moves by the mover's 1-ply value; the last opponent ply is searched in full.
    """

    def __init__(self, depth: int = 2, top_k: int = 12, alpha: float = 0.5, w_partial: float = 1.0,
                 w_marker: float = 1.0, opponent: str = "paranoid", seed: int | None = None,
                 name: str | None = None):
        self.depth = depth
        self.top_k = top_k
        self.eval = Evaluator(alpha, w_partial, w_marker)
        self.opponent = opponent
        self.rng = Random(seed) if seed is not None else None
        self.name = name or f"search{depth}"

    def _ordered(self, st: SimState, final: bool):
        scored = self.eval.child_values(st, st.to_move, final)
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored

    def _search(self, st: SimState, depth: int, me: int, final: bool) -> float:
        if depth == 0 or sim.round_over(st.sources):
            return self.eval.value(st, me, final)
        if depth == 1 and st.to_move == me:
            # last own ply: the children are leaves valued by the same 1-ply value that orders them,
            # so the max over the top_k ordered children is the max over all children
            return max(v for v, _, _ in self.eval.child_values(st, me, final))
        if st.to_move != me and depth == 1 and self.opponent == "paranoid":
            # leaf ply: no ordering needed, just the minimum over all replies
            return min(v for v, _, _ in self.eval.child_values(st, me, final))
        scored = self._ordered(st, final)
        if st.to_move == me:
            return max(self._search(c, depth - 1, me, final) for _, _, c in scored[: self.top_k])
        if self.opponent == "greedy":
            return self._search(scored[0][2], depth - 1, me, final)
        return min(self._search(c, depth - 1, me, final) for _, _, c in scored[: self.top_k])

    def scores_state(self, st: SimState) -> list[tuple[float, int]]:
        me = st.to_move
        final = sim.game_ends_after_round(st.boards)
        scored = self._ordered(st, final)
        if self.depth <= 1:
            return [(v, a) for v, a, _ in scored]
        out = [(self._search(c, self.depth - 1, me, final), a) for _, a, c in scored[: self.top_k]]
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    def scores(self, turn) -> list[tuple[float, int]]:
        """(value, action) for the searched candidate moves, best first."""
        return self.scores_state(sim.from_turn(turn))

    def act(self, turn) -> int:
        out = self.scores(turn)
        best = out[0][0]
        ties = [a for v, a in out if v >= best - 1e-9]
        return self.rng.choice(ties) if self.rng is not None else min(ties)


PRESETS = {
    "greedy": dict(depth=1, alpha=0.0, w_marker=0.0),
    "minimax2": dict(depth=2, alpha=1.0, opponent="paranoid"),
    # SFT teacher, chosen on calibration seeds 30000-30099 (research/PLAN.md, section 5)
    "teacher": dict(depth=3, top_k=8, alpha=0.5, opponent="paranoid", w_partial=0.5),
    # held-out evaluation opponent and rollout policy (research/PLAN2.md): 1-ply, alpha 0.5, partial-line credit
    "g05": dict(depth=1, alpha=0.5, w_partial=0.5, w_marker=1.0),
}


def make_agent(spec: str, seed: int | None = None):
    """Agent factory. Specs: 'random', a preset name, or 'search:depth=2,alpha=0.5,top_k=12,...'."""
    if spec == "random":
        return RandomAgent(seed)
    if spec in PRESETS:
        return SearchAgent(seed=seed, name=spec, **PRESETS[spec])
    if spec.startswith("endaware"):
        # endaware:R=7,P=30[,base=teacher]: a preset whose evaluator penalises its own early full row
        kv = dict(x.split("=") for x in spec.split(":", 1)[1].split(",")) if ":" in spec else {}
        agent = SearchAgent(seed=seed, name=spec, **PRESETS[kv.get("base", "teacher")])
        ev = agent.eval
        agent.eval = EndAwareEvaluator(int(kv.get("R", 7)), float(kv.get("P", 30)),
                                       alpha=ev.alpha, w_partial=ev.w_partial, w_marker=ev.w_marker)
        return agent
    if spec.startswith("search"):
        kwargs = {}
        if ":" in spec:
            for kv in spec.split(":", 1)[1].split(","):
                k, v = kv.split("=")
                kwargs[k] = v if k == "opponent" else (int(v) if k in ("depth", "top_k") else float(v))
        return SearchAgent(seed=seed, name=spec, **kwargs)
    raise ValueError(f"unknown agent spec {spec!r}")
