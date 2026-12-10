"""Generate the 4-row Table IV inference ablation table from two-seat game records.

Table IV evaluates the same model checkpoint under a 2x2 inference ablation:
  - prompt: without --legal_list vs with --legal_list
  - decoding: raw vs constrained

Reads `games_{mode}_{opponent}.jsonl` (written by `evaluation.eval_llm`) directly from the
per-game records (each seed played twice with seats swapped).

Usage:
  python -m evaluation.table4 --no_list eval_out/table4/no_list --legal_list eval_out/table4/legal_list
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from evaluation.arena import _bootstrap_ci


def load_game_records(path: str) -> tuple[dict, list[dict]]:
    with open(path, encoding="utf-8") as f:
        header = json.loads(next(f))
        meta = header.get("meta", {})
        recs = [json.loads(line) for line in f if line.strip()]
    return meta, recs


def summarize_records(recs: list[dict]) -> dict:
    if not recs:
        raise ValueError("No game records found.")
    sa = np.array([r["scores"][r["seat_of_a"]] for r in recs], dtype=float)
    sb = np.array([r["scores"][1 - r["seat_of_a"]] for r in recs], dtype=float)
    win = np.array([
        1.0 if r["winners"] == [r["seat_of_a"]] else 0.5 if len(r["winners"]) == 2 else 0.0
        for r in recs
    ], dtype=float)
    seeds = np.array([r["seed"] for r in recs], dtype=int)
    a_moves = sum(sum(1 for m in r["movers"] if m == r["seat_of_a"]) for r in recs)
    illegal = sum(len(r["illegal"]) for r in recs)
    return {
        "games": len(recs),
        "seeds": int(len(np.unique(seeds))),
        "score_a": float(sa.mean()),
        "score_a_ci": _bootstrap_ci(sa, seeds),
        "score_b": float(sb.mean()),
        "diff": float((sa - sb).mean()),
        "diff_ci": _bootstrap_ci(sa - sb, seeds),
        "win_a": float(win.mean()),
        "win_a_ci": _bootstrap_ci(win, seeds),
        "illegal_moves": int(illegal),
        "a_moves": int(a_moves),
        "illegal_rate": illegal / max(1, a_moves),
        "games_with_illegal": float(np.mean([bool(r["illegal"]) for r in recs])),
        "rounds": float(np.mean([r["rounds"] for r in recs])),
    }


def build_table4(no_list_dir: str, legal_list_dir: str, opponent: str = "teacher") -> tuple[list[dict], str]:
    fname_opp = opponent.replace(":", "_")
    specs = [
        ("No legal list", "raw", os.path.join(no_list_dir, f"games_raw_{fname_opp}.jsonl")),
        ("No legal list", "constrained", os.path.join(no_list_dir, f"games_constrained_{fname_opp}.jsonl")),
        ("Legal list", "raw", os.path.join(legal_list_dir, f"games_raw_{fname_opp}.jsonl")),
        ("Legal list", "constrained", os.path.join(legal_list_dir, f"games_constrained_{fname_opp}.jsonl")),
    ]
    rows = []
    lines = [
        "| Prompt | Decoding | Games | Own score [95% CI] | Opp score | Diff | Win % | Illegal % (n/total) | Rounds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for prompt_label, mode, path in specs:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing game record file: {path}")
        _, recs = load_game_records(path)
        s = summarize_records(recs)
        s.update(prompt=prompt_label, mode=mode, opponent=opponent, path=path)
        rows.append(s)
        lo, hi = s["score_a_ci"]
        ill_str = f"{100 * s['illegal_rate']:.2f}% ({s['illegal_moves']}/{s['a_moves']})"
        lines.append(
            f"| {prompt_label} | {mode} | {s['games']} ({s['seeds']}x2) "
            f"| {s['score_a']:.1f} [{lo:.1f}, {hi:.1f}] | {s['score_b']:.1f} "
            f"| {s['diff']:+.1f} | {100 * s['win_a']:.1f}% | {ill_str} | {s['rounds']:.2f} |"
        )
    return rows, "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Table IV from two-seat game records.")
    ap.add_argument("--no_list", required=True, help="eval dir run without --legal_list")
    ap.add_argument("--legal_list", required=True, help="eval dir run with --legal_list")
    ap.add_argument("--opponent", default="teacher", help="opponent spec used in eval_llm (default: teacher)")
    ap.add_argument("--out", default=None, help="optional path to write the Markdown table")
    ap.add_argument("--json", action="store_true", help="print rows as JSON instead of Markdown")
    args = ap.parse_args()

    rows, md = build_table4(args.no_list, args.legal_list, opponent=args.opponent)
    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    print(json.dumps(rows, indent=2) if args.json else md)


if __name__ == "__main__":
    main()
