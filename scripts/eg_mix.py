"""Build the SFT mix for game-end-control DAgger (training/sft/endgame_dagger.py records).

  corrections (kind delay/illegal, any temperature): all, repeated --dup times
  keep (student's own move vs random, T=0 games only): up to --keep
  anchor (student's own move vs other opponents, T=0): up to --anchor
Validation = the corrections of 10% of seeds (no duplication); anchors are checked by dev evals.

python scripts/eg_mix.py --out DIR/mix --dup 2 --keep 40000 --anchor 30000 IN1.jsonl.gz [IN2 ...]
"""
import argparse
import gzip
import json
import random
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="prefix: writes <out>_train.jsonl.gz and <out>_val.jsonl.gz")
ap.add_argument("--dup", type=int, default=2)
ap.add_argument("--keep", type=int, default=40000)
ap.add_argument("--anchor", type=int, default=30000)
ap.add_argument("inputs", nargs="+")
args = ap.parse_args()

recs = []
for p in args.inputs:
    with gzip.open(p, "rt") as f:
        recs += [json.loads(l) for l in f]
rng = random.Random(0)
is_val = lambda r: (r["seed"] * 2654435761) % 10 == 0
train, val = [], []
for r in recs:
    (val if is_val(r) else train).append(r)
corr = [r for r in train if r["kind"] in ("delay", "illegal")]
keep = [r for r in train if r["kind"] == "keep" and r["temperature"] == 0]
anchor = [r for r in train if r["kind"] == "anchor"]
keep = rng.sample(keep, min(args.keep, len(keep)))
anchor = rng.sample(anchor, min(args.anchor, len(anchor)))
mix = corr * args.dup + keep + anchor
rng.shuffle(mix)
val = [r for r in val if r["kind"] in ("delay", "illegal")]  # SFT val tracks how many corrections are learned
for name, rows in (("train", mix), ("val", val)):
    with gzip.open(f"{args.out}_{name}.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(name, len(rows), dict(Counter(r["kind"] for r in rows)))
