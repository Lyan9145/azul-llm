"""Run probe agents in the arena (CPU only); save summaries and game records.

PYTHONPATH=.:research/probes python research/probes/run_probe.py --a "mcroll:k=6,n=16" \
    --b "random;greedy;teacher" --seeds 30000:30100 --workers 48 --out <dir>
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import probe_agents  # noqa: F401  (patches make_agent and the env's turn builder before the pool forks)
from multiprocessing import get_context
import evaluation.arena as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seeds", default="30000:30100")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = A.parse_seeds(args.seeds)
    pool = get_context("fork").Pool(args.workers)
    for a in args.a.split(";"):
        for b in args.b.split(";"):
            t = time.time()
            recs = A.play_match(a, b, seeds, pool=pool)
            s = A.summarize(recs)
            s.update(a=a, b=b, seconds=time.time() - t, seeds=args.seeds)
            print(A.fmt(a, b, s), " %.0fs" % s["seconds"], flush=True)
            with open(os.path.join(args.out, "summary.jsonl"), "a") as f:
                f.write(json.dumps(s) + "\n")
            A.save_records(os.path.join(args.out, "games_%s_vs_%s.jsonl" % (a.replace(":", "_").replace(",", "_"), b)), recs, s)
    pool.close()


if __name__ == "__main__":
    main()
