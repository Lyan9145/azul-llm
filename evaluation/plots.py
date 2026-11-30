"""Report figures.

  score_panels.png  own score per agent, one panel per opponent (test seeds, mean and 95% CI)
  rl_curves.png     RL dev evals: own score and win rate vs iteration (two panels, shared x)

python -m evaluation.plots --summaries ~/data/azul-llm/eval/*/summary.jsonl \
    --rl_logs ~/data/azul-llm/ckpt/rl1/log.jsonl ~/data/azul-llm/ckpt/rl2/log.jsonl --out research/figures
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
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
REF = "#a3a29c"  # classical reference agents: neutral, not a series hue

# (summary tag, display label); classical agents (no "[...]" in the tag) are drawn as references
DEFAULT_ORDER = [
    ("base[raw,none,T=0.0]", "Base model, free text"),
    ("base[constrained,none,T=0.0]", "Base model, legal-move masking"),
    ("sft1[raw,none,T=0.0]", "SFT"),
    ("dagger1[raw,none,T=0.0]", "SFT + DAgger"),
    ("rl1[raw,none,T=0.0]", "SFT + DAgger + RL"),
    ("rl2[raw,none,T=0.0]", "SFT + DAgger + RL (continued)"),
    ("random", "Random agent"),
    ("greedy", "Greedy agent"),
    ("teacher", "Teacher (depth-3 search)"),
]


def _style(ax, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def score_panels(data, order, out_path, opponents=("random", "greedy", "teacher")):
    rows = [(tag, label) for tag, label in order if any((tag, o) in data for o in opponents)]
    fig, axes = plt.subplots(1, len(opponents), figsize=(11, 0.42 * len(rows) + 1.6), sharey=True,
                             facecolor=SURFACE)
    y = list(range(len(rows)))[::-1]
    xmax = max(data[(t, o)]["score_a_ci"][1] for t, _ in rows for o in opponents if (t, o) in data) * 1.18
    for ax, opp in zip(axes, opponents):
        _style(ax)
        for yi, (tag, _) in zip(y, rows):
            s = data.get((tag, opp))
            if s is None:
                continue
            m, (lo, hi) = s["score_a"], s["score_a_ci"]
            ax.barh(yi, m, height=0.56, color=REF if "[" not in tag else SERIES[0])
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
            ax.text(hi + 1, yi, f"{m:.1f}", va="center", ha="left", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(f"vs {opp}", loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("own score per game", color=TEXT2, fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label for _, label in rows], color=TEXT, fontsize=9)
    fig.suptitle("Post-training takes the 0.8B model from ~1 point per game to outscoring its teacher vs random "
                 "and greedy\n(test seeds, 1000 games per bar, 95% CI)", x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def load_rl_evals(paths):
    """Concatenate eval records of consecutive RL runs (later runs continue the iteration count)."""
    out, offset = [], 0
    for k, path in enumerate(paths):
        if not os.path.exists(path):
            continue
        evals = [json.loads(l) for l in open(path) if l.startswith('{"iter"') and "eval_" in l]
        last = offset
        for e in evals:
            if k > 0 and e["iter"] == 0:
                continue  # same weights as the previous run's final eval
            out.append({**e, "iter": e["iter"] + offset})
            last = e["iter"] + offset
        offset = last
    return out


def rl_curves(evals, out_path, opponents=("greedy", "teacher"), boundary=None):
    if not evals:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True, facecolor=SURFACE)
    panels = [("score", "own score (dev seeds)", 1.0, "{:.1f}"), ("win", "win rate % (dev seeds)", 100.0, "{:.0f}%")]
    for ax, (key, ylabel, scale, fmt) in zip(axes, panels):
        _style(ax, grid_axis="y")
        for i, opp in enumerate(opponents):
            pts = [(e["iter"], scale * e[f"eval_{opp}_{key}"]) for e in evals if f"eval_{opp}_{key}" in e]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=f"vs {opp}")
            ax.text(xs[-1] + 2, ys[-1], f"vs {opp}: " + fmt.format(ys[-1]), color=TEXT, fontsize=8.5, va="center")
        if boundary:
            ax.axvline(boundary, color=REF, linewidth=1, linestyle="--")
            ax.text(boundary + 2, 1.0, "rl2 →", transform=ax.get_xaxis_transform(),
                    color=TEXT2, fontsize=8.5, va="top")
        ax.set_xlabel("RL iteration (128 games each)", color=TEXT2, fontsize=9)
        ax.set_title(ylabel, loc="left", color=TEXT, fontsize=10)
        ax.set_xlim(right=max(e["iter"] for e in evals) * 1.22)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.suptitle("RL on top of SFT + DAgger: dev-set evals every 10 iterations (200 games per point); rl2 continues from rl1's last weights",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--rl_logs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {}
    for path in args.summaries:
        for line in open(path):
            s = json.loads(line)
            if s.get("seeds", "10000:10500") == "10000:10500":
                data[(s["a"], s["b"])] = s
    score_panels(data, DEFAULT_ORDER, os.path.join(args.out, "score_panels.png"))
    if args.rl_logs:
        evals = load_rl_evals(args.rl_logs)
        first = [json.loads(l) for l in open(args.rl_logs[0]) if l.startswith('{"iter"') and "eval_" in l]
        boundary = first[-1]["iter"] if len(args.rl_logs) > 1 and len(evals) > len(first) else None
        rl_curves(evals, os.path.join(args.out, "rl_curves.png"), boundary=boundary)


if __name__ == "__main__":
    main()
