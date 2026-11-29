"""Report figures: own score by agent (bar) and RL dev-eval curves (lines).

python -m evaluation.plots --summaries ~/data/azul-llm/eval/*/summary.jsonl --rl_log ~/data/azul-llm/ckpt/rl1/log.jsonl \
    --out research/figures
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated all-pairs)
REF = "#a3a29c"  # reference (classical) agents: neutral, not a series hue


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def score_bars(rows, opponent, out_path, title):
    """rows: list of (label, score, ci_lo, ci_hi, is_reference)."""
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.2), facecolor=SURFACE)
    _style(ax)
    y = list(range(len(rows)))[::-1]
    for yi, (label, s, lo, hi, ref) in zip(y, rows):
        ax.barh(yi, s, height=0.5, color=REF if ref else SERIES[0], edgecolor=SURFACE, linewidth=2)
        ax.errorbar(s, yi, xerr=[[s - lo], [hi - s]], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
        ax.text(hi + 0.8, yi, f"{s:.1f}", va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color=TEXT, fontsize=9)
    ax.set_xlabel(f"Own score per game vs {opponent} (mean, 95% CI)", color=TEXT2, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlim(0, max(r[3] for r in rows) * 1.12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def rl_curves(log_path, out_path, opponents=("greedy", "teacher")):
    evals = [json.loads(l) for l in open(log_path) if l.startswith('{"iter"') and "eval_" in l]
    if not evals:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for i, opp in enumerate(opponents):
        xs = [e["iter"] for e in evals if f"eval_{opp}_score" in e]
        ys = [e[f"eval_{opp}_score"] for e in evals if f"eval_{opp}_score" in e]
        ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=f"vs {opp}")
        ax.text(xs[-1] + 1, ys[-1], f"vs {opp}: {ys[-1]:.1f}", color=TEXT, fontsize=9, va="center")
    ax.set_xlabel("RL iteration", color=TEXT2, fontsize=9)
    ax.set_ylabel("Own score (dev seeds)", color=TEXT2, fontsize=9)
    ax.set_title("RL: own score on dev seeds during training", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--rl_log", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default=None, help="comma-separated agent tags in display order")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {}
    for path in args.summaries:
        for line in open(path):
            s = json.loads(line)
            data[(s["a"], s["b"])] = s
    agents = args.order.split(",") if args.order else sorted({a for a, _ in data})
    for opp in ("random", "greedy", "teacher"):
        rows = []
        for a in agents:
            s = data.get((a, opp))
            if s:
                ref = "[" not in a  # classical agents have no decoding tag
                rows.append((a, s["score_a"], s["score_a_ci"][0], s["score_a_ci"][1], ref))
        if rows:
            score_bars(rows, opp, os.path.join(args.out, f"score_vs_{opp}.png"),
                       f"Own score vs {opp} opponent (test seeds, seats swapped)")
    if args.rl_log:
        rl_curves(args.rl_log, os.path.join(args.out, "rl_curves.png"))


if __name__ == "__main__":
    main()
