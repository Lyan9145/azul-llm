"""Report figures.

  score_panels.png  own score per agent, one panel per opponent (test seeds, mean and 95% CI)
  rl_curves.png     RL dev evals: own score vs iteration, round 1 and round 2 (final lineage) side by side

C=~/data/azul-llm/ckpt
python -m evaluation.plots --summaries ~/data/azul-llm/eval/*/summary.jsonl \
    --rl_logs $C/rl1/log.jsonl $C/rl2/log.jsonl \
    --rl_round2 "rl3=$C/rl3a_mc/log.jsonl" "rl4=$C/rl4_r35/log.jsonl" "rl5=$C/rl5_cont/log.jsonl:50" \
                "rl6b=$C/rl6b_lr1/log.jsonl" --out research/figures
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
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order
OPP_COLOR = {"greedy": SERIES[0], "teacher": SERIES[1], "g05": SERIES[2], "random": SERIES[3]}  # colour follows the opponent
REF = "#a3a29c"  # classical reference agents: neutral, not a series hue

# (summary tag, display label); classical agents (no "[...]" in the tag) are drawn as references
DEFAULT_ORDER = [
    ("base[raw,none,T=0.0]", "Base model, free text"),
    ("base[constrained,none,T=0.0]", "Base model, legal-move masking"),
    ("sft1[raw,none,T=0.0]", "SFT"),
    ("dagger1[raw,none,T=0.0]", "SFT + DAgger"),
    ("rl2[raw,none,T=0.0]", "SFT + DAgger + RL (round 1, rl2)"),
    ("rl3a_avg[raw,none,T=0.0]", "+ RL v3, MC baseline (rl3)"),
    ("rl4_r35_avg60_100[raw,none,T=0.0]", "+ game-end control (rl4)"),
    ("rl6b_avg50_60[raw,none,T=0.0]", "+ RL continuation (rl6b, final)"),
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
    for tick, (_, label) in zip(axes[0].get_yticklabels(), rows):
        if "final" in label:
            tick.set_fontweight("bold")
    fig.suptitle("Post-training takes the 0.8B model from ~1 point per game to outscoring its depth-3 search teacher "
                 "against every opponent\n(test seeds, 1000 games per bar, 95% CI)", x=0.01, ha="left", color=TEXT,
                 fontsize=11)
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


def _read_evals(path, stop=None):
    evals = [json.loads(l) for l in open(path) if l.startswith('{"iter"') and "eval_" in l]
    return [e for e in evals if stop is None or e["iter"] <= stop]


def _end_labels(ax, ends, min_gap):
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    ends = sorted(ends, key=lambda t: t[1])
    placed = []
    for x, y, text in ends:
        y_lab = max(y, placed[-1] + min_gap) if placed else y
        placed.append(y_lab)
        ax.text(x, y_lab, text, color=TEXT, fontsize=8.5, va="center", ha="left")


def rl_curves(round1, round2, out_path):
    """round1: eval records with a continuous iteration count (rl1 -> rl2), plus the rl2 boundary.
    round2: [(label, eval records)] along the final lineage; each phase starts from the previous phase's
    selected checkpoint (weight average, or the end-game DAgger model before rl4), so segments are not joined."""
    r1, boundary = round1
    w1 = max(e["iter"] for e in r1) if r1 else 0
    offsets, x = [], 0
    for _, ev in round2:
        offsets.append(x)
        x += max(e["iter"] for e in ev)
    w2 = x
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [w1 * 1.25 or 1, w2 * 1.25 or 1]})
    ys_all = []

    ax = axes[0]
    _style(ax, grid_axis="y")
    ends = []
    for opp in ("greedy", "teacher"):
        pts = [(e["iter"], e[f"eval_{opp}_score"]) for e in r1 if f"eval_{opp}_score" in e]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ys_all += ys
        ax.plot(xs, ys, color=OPP_COLOR[opp], linewidth=2, marker="o", markersize=4)
        ends.append((xs[-1] + w1 * 0.03, ys[-1], f"{opp} {ys[-1]:.1f}"))
    if boundary:
        ax.axvline(boundary, color=REF, linewidth=1, linestyle="--")
        ax.text(boundary + w1 * 0.02, 0.99, "rl2", transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=8.5,
                va="top")
    ax.text(w1 * 0.02, 0.99, "rl1", transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=8.5, va="top")
    ax.set_xlim(-w1 * 0.03, w1 * 1.25)
    ax.set_title("Round 1: SFT + DAgger, then RL\n(dev seeds 20000-20099, 200 games/point, 128 games/iteration)",
                 loc="left", color=TEXT, fontsize=9.5)
    ax.set_xlabel("RL iteration", color=TEXT2, fontsize=9)
    ax.set_ylabel("own score per game (dev seeds)", color=TEXT2, fontsize=9)
    r1_ends = ends

    ax = axes[1]
    _style(ax, grid_axis="y")
    ends = []
    for opp in ("random", "greedy", "g05", "teacher"):
        last = None
        for (label, ev), off in zip(round2, offsets):
            pts = [(e["iter"] + off, e[f"eval_{opp}_score"]) for e in ev if f"eval_{opp}_score" in e]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ys_all += ys
            ax.plot(xs, ys, color=OPP_COLOR[opp], linewidth=2, marker="o", markersize=4,
                    label=f"vs {opp}" if last is None else None)
            last = (xs[-1], ys[-1])
        if last:
            ends.append((last[0] + w2 * 0.03, last[1], f"{opp} {last[1]:.1f}"))
    for (label, _), off in zip(round2, offsets):
        if off:
            ax.axvline(off, color=REF, linewidth=1, linestyle="--")
        ax.text(off + w2 * 0.01, 0.99, label, transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=8.5,
                va="top")
    ax.set_xlim(-w2 * 0.02, w2 * 1.16)
    ax.set_title("Round 2: final lineage rl3 → rl4 (after game-end DAgger) → rl5 → rl6b\n"
                 "(dev seeds 20000-20149, 300 games/point, 256 games/iteration)", loc="left", color=TEXT, fontsize=9.5)
    ax.set_xlabel("cumulative RL iteration along the lineage", color=TEXT2, fontsize=9)

    lo, hi = min(ys_all), max(ys_all)
    gap = (hi - lo) * 0.045
    _end_labels(axes[0], r1_ends, gap)
    _end_labels(axes[1], ends, gap)
    axes[1].set_ylim(lo - 2, hi + 4)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right", ncol=4,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("RL dev evals: own score per game vs each opponent", x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--rl_logs", nargs="*", default=[], help="round-1 RL logs in order (rl1 rl2)")
    ap.add_argument("--rl_round2", nargs="*", default=[],
                    help="round-2 lineage phases as label=path[:last_iter_used]")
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
    if args.rl_logs or args.rl_round2:
        evals = load_rl_evals(args.rl_logs)
        first = _read_evals(args.rl_logs[0]) if args.rl_logs else []
        boundary = first[-1]["iter"] if len(args.rl_logs) > 1 and len(evals) > len(first) else None
        round2 = []
        for spec in args.rl_round2:
            label, path = spec.split("=", 1)
            path, _, stop = path.partition(":")
            round2.append((label, _read_evals(path, int(stop) if stop else None)))
        rl_curves((evals, boundary), round2, os.path.join(args.out, "rl_curves.png"))


if __name__ == "__main__":
    main()
