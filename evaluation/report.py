"""Aggregate arena summaries into one markdown results table.

python -m evaluation.report ~/data/azul-llm/eval/*/summary.jsonl [--opponents random,greedy,teacher]
"""

import argparse
import json
from collections import OrderedDict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--opponents", default="random,greedy,teacher")
    ap.add_argument("--seeds", default=None, help="only keep rows evaluated on this seed range")
    args = ap.parse_args()
    opps = args.opponents.split(",")
    rows: "OrderedDict[str, dict]" = OrderedDict()
    for path in args.files:
        for line in open(path):
            s = json.loads(line)
            if args.seeds and s.get("seeds", args.seeds) != args.seeds:
                continue
            rows.setdefault(s["a"], {})[s["b"]] = s  # later entries win
    head = "| Agent | illegal % (raw) | " + " | ".join(f"vs {o}: score [95% CI] / win %" for o in opps) + " |"
    print(head)
    print("|" + "---|" * (2 + len(opps)))
    for agent, by_opp in rows.items():
        cells = []
        illegal = [by_opp[o]["illegal_rate"] for o in opps if o in by_opp]
        for o in opps:
            s = by_opp.get(o)
            if s is None:
                cells.append("—")
                continue
            lo, hi = s["score_a_ci"]
            cells.append(f"{s['score_a']:.1f} [{lo:.1f}, {hi:.1f}] vs {s['score_b']:.1f} / {100 * s['win_a']:.1f}")
        ill = f"{100 * max(illegal):.1f}" if illegal else "—"
        print(f"| {agent} | {ill} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
