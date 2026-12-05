"""Probe: the LLM with row-completing moves masked out (game-end control without training).

The LLM decodes in constrained mode over its legal moves minus those that would newly complete a
wall row of its own in a round before R (training/sft/endgame_dagger.completes_row_early). If every
legal move is excluded, all are allowed. This is the label source for "self-masked" DAgger.

PYTHONPATH=. python research/probes/delay_mask.py --model CKPT --R 6,7,8 --opponents random --seeds 20000:20150
"""
import argparse
import time
from multiprocessing import get_context

from evaluation.arena import fmt, parse_seeds, play_match, summarize
from training.sft.endgame_dagger import completes_row_early


def opp_max_row(turn):
    """Tiles in the opponent's fullest wall row after settling its full pattern lines."""
    from agents import sim
    st = sim.from_turn(turn)
    rows, _, _ = sim.settle(st.boards[1 - st.to_move])
    return max(sim.POPCOUNT[r] for r in rows)


def allowed_moves(turn, R, K=None):
    """Legal moves minus early row completions; with K, only while the opponent's fullest wall row
    holds at most K tiles (a board-visible proxy for "the opponent cannot end the game soon")."""
    legal = turn["legal_action_ids"]
    if K is not None and opp_max_row(turn) > K:
        return legal
    ok = [a for a in legal if not completes_row_early(turn, a, R)]
    return ok or legal


class MaskedLLM:
    def __init__(self, player, R, K=None):
        self.p, self.R, self.K = player, R, K

    def act_batch(self, turns):
        allowed = [allowed_moves(t, self.R, self.K) for t in turns]
        prompts = [self.p.prompt_ids(t) for t in turns]
        return [(d.action, d.text) for d in self.p.decide_ids(prompts, allowed)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--R", default="8")
    ap.add_argument("--K", default="none", help="comma list of opponent-max-row thresholds (none = always mask)")
    ap.add_argument("--opponents", default="random")
    ap.add_argument("--seeds", default="20000:20150")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    pool = get_context("fork").Pool(args.workers)
    from agents.llm import LLMPlayer, load_model
    model, tok = load_model(args.model)
    player = LLMPlayer(model, tok, mode="constrained", temperature=0.0, max_batch=512)
    Ks = [None if k == "none" else int(k) for k in args.K.split(",")]
    for R in [int(r) for r in args.R.split(",")]:
      for K in Ks:
        for opp in args.opponents.split(";"):
            t = time.time()
            recs = play_match(MaskedLLM(player, R, K), opp, parse_seeds(args.seeds), pool=pool)
            s = summarize(recs)
            print(fmt(f"masked R={R} K={K}", opp, s), f"rounds {sum(r.rounds for r in recs) / len(recs):.2f}",
                  f"{time.time() - t:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
