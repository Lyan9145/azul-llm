"""Outcome-based RL for the Azul LLM player (research/PLAN.md section 9, points-oriented).

Each iteration:
  1. Rollouts. `seeds_per_iter` deal seeds x `group` games each. A group shares the seed, the
     opponent and the LLM's seat, so its games see identical factory deals in rounds 1-5 and
     differ only through decisions. The LLM samples at T=1 (raw decoding). Classical opponents
     run in a process pool.
  2. Returns. A move made in round k gets the reward-to-go of the realised scores,
         R_k = [(S_me_final - S_me_start(k)) - alpha * (S_opp_final - S_opp_start(k))] / sigma
               + beta * w
     with w in {+1, 0, -1}. alpha < 1 favours own points, which is what the user asked for.
     Training is only against fixed opponents, so the own-score term cannot be inflated by
     self-play collusion.
  3. Advantage. --baseline group: A = R_k - mean over the group of R_k (same round).
     --baseline mc (RL v3, research/PLAN2.md section 5): A = R_k - (a_k + b_k * V(s)), where V(s) is
     the mean return-to-go of `v_n` classical rollouts from the decision state (training/rl/mc_value.py,
     computed on CPU while the LLM plays) and (a_k, b_k) is a least-squares fit of R on V over the
     batch's round-k decisions (per round and opponent with --v_calib round_opp). Scores only change
     at round end, so R_k is also the return-to-go from every move of round k: the baseline is per
     move, the return per round.
     Then A is divided by the batch std. Illegal or unparsable outputs get A = -illegal_adv instead.
  4. Update. PPO-clip on a length-normalised sequence ratio (GSPO-style), clip-higher, old
     log-probs recomputed by the trainer, optional k3 KL to the reference policy.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

from azul_env import AzulEnv


# ---------------------------------------------------------------- rollouts
def rollout(player, specs_by_group, pool, max_batch=512, vpool=None, vcfg=None, timing=None):
    """Play all games in lockstep. specs_by_group: list of (seed, opponent_spec, llm_seat, n_games).

    Returns (games, decisions):
      games[g]     = dict(seed, opp, seat, group, round_start={k: [s0, s1]}, final=[s0, s1], winners)
      decisions[i] = dict(game, round, prompt_ids, tokens, illegal[, v])
    With `vpool`, every LLM decision state is also sent to the value workers (mc_value) and its V
    is stored as decisions[i]["v"]. `timing` (dict) receives wall-time totals: LLM decoding, waiting
    for the opponent pool, waiting for the value pool after the last move.
    """
    from training.rl.mc_value import mc_value
    from evaluation.arena import _classical_act

    envs, turns, games = [], [], []
    for gi, (seed, opp, seat, n) in enumerate(specs_by_group):
        for _ in range(n):
            env = AzulEnv()
            envs.append(env)
            turns.append(env.reset(seed))
            games.append({"seed": seed, "opp": opp, "seat": seat, "group": gi, "round_start": {}, "final": None})
    fallback = [random.Random(1_000_003 * g + 17) for g in range(len(games))]
    decisions = []
    v_results = []
    tm = defaultdict(float)
    active = list(range(len(games)))
    while active:
        llm_g, opp_g = [], []
        for g in active:
            obs = turns[g]["observation"]
            games[g]["round_start"].setdefault(obs["round_number"], [b["score"] for b in obs["boards"]])
            (llm_g if turns[g]["current_player"] == games[g]["seat"] else opp_g).append(g)
        res = pool.map_async(_classical_act, [(games[g]["opp"], turns[g]) for g in opp_g],
                             chunksize=max(1, len(opp_g) // 64)) if opp_g else None
        chosen = {}
        if llm_g:
            if vpool is not None:  # snapshot the states now; values are computed while the LLM plays
                jobs = [(pickle.dumps(envs[g]._state, protocol=pickle.HIGHEST_PROTOCOL), vcfg["me"],
                         vcfg["opp_model"].get(games[g]["opp"], "greedy"), vcfg["n"],
                         (vcfg["seed"] * 1_000_003 + len(decisions) + j) & 0xFFFFFFF,
                         vcfg["alpha"], vcfg["beta"], vcfg["sigma"]) for j, g in enumerate(llm_g)]
                v_results.append(vpool.map_async(mc_value, jobs, chunksize=max(1, len(jobs) // (4 * vcfg["workers"]))))
            prompts = [player.prompt_ids(turns[g]) for g in llm_g]
            legal = [turns[g]["legal_action_ids"] for g in llm_g]
            t0 = time.time()
            out = player.decide_ids(prompts, legal)
            tm["t_llm"] += time.time() - t0
            for g, p, lg, d in zip(llm_g, prompts, legal, out):
                bad = d.action is None or d.action not in lg
                decisions.append({"game": g, "round": turns[g]["observation"]["round_number"],
                                  "prompt_ids": p, "tokens": d.tokens, "illegal": bad,
                                  "behav_lp": d.logprob})
                chosen[g] = fallback[g].choice(lg) if bad else d.action
        if res is not None:
            t0 = time.time()
            for g, a in zip(opp_g, res.get()):
                chosen[g] = a
            tm["t_opp_wait"] += time.time() - t0
        still = []
        for g in active:
            turns[g] = envs[g].step(chosen[g])
            if turns[g]["terminated"]:
                games[g]["final"] = turns[g]["result"]["scores"]
                games[g]["winners"] = turns[g]["result"]["winners"]
            else:
                still.append(g)
        active = still
    if vpool is not None:
        t0 = time.time()
        vals = [v for r in v_results for v in r.get()]
        tm["t_v_wait"] += time.time() - t0
        assert len(vals) == len(decisions)
        for d, v in zip(decisions, vals):
            d["v"] = v
    if timing is not None:
        timing.update(tm)
    return games, decisions


def compute_advantages(games, decisions, alpha, sigma, beta, gamma, illegal_adv, baseline="group", stats=None,
                       v_calib="round"):
    """Round-level reward-to-go; group baseline per (group, round) or calibrated per-move MC baseline;
    batch-std normalisation. `stats` (dict) receives baseline diagnostics. v_calib: fit the MC
    calibration (a + b * V) per round ("round") or per (round, opponent) ("round_opp")."""
    def ret(g, k):
        seat, fin, rs = g["seat"], g["final"], g["round_start"]
        rounds = sorted(r for r in rs if r >= k)
        total = 0.0
        for j, r in enumerate(rounds):
            end = rs.get(r + 1, fin)
            d_me = end[seat] - rs[r][seat]
            d_opp = end[1 - seat] - rs[r][1 - seat]
            total += gamma ** j * (d_me - alpha * d_opp) / sigma
        w = 1.0 if g["winners"] == [seat] else (0.0 if len(g["winners"]) == 2 else -1.0)
        return total + beta * gamma ** (len(rounds) - 1) * w

    R = np.array([ret(games[d["game"]], d["round"]) for d in decisions])
    by_key = defaultdict(list)
    for i, d in enumerate(decisions):
        by_key[(games[d["game"]]["group"], d["round"])].append(i)
    A = np.zeros(len(decisions))
    A_loo = np.zeros(len(decisions))  # diagnostic: leave-one-out group baseline
    for key, idx in by_key.items():
        # mean over *games* in the group (each game counted once per round)
        per_game = {}
        for i in idx:
            per_game.setdefault(decisions[i]["game"], R[i])
        b = float(np.mean(list(per_game.values())))
        n = len(per_game)
        A[idx] = R[idx] - b if n > 1 else 0.0
        A_loo[idx] = (R[idx] - b) * n / (n - 1) if n > 1 else 0.0
    if decisions and "v" in decisions[0]:
        V = np.array([d["v"] for d in decisions])
        rnd = np.array([d["round"] for d in decisions])
        opp = np.array([games[d["game"]]["opp"] for d in decisions])

        def calibrated(m):
            """R - (a + b * V) on mask m: least squares, slope clipped to [0, 2] (slope 1 if too few points)."""
            b_k = float(np.clip(np.polyfit(V[m], R[m], 1)[0], 0.0, 2.0)) if m.sum() >= 8 and V[m].std() > 1e-8 else 1.0
            a_k = float(R[m].mean() - b_k * V[m].mean())
            return R[m] - (a_k + b_k * V[m]), b_k

        A_mc = np.zeros(len(decisions))
        A_mco = np.zeros(len(decisions))
        for k in np.unique(rnd):
            m = rnd == k
            A_mc[m], b_k = calibrated(m)
            for o in np.unique(opp[m]):
                A_mco[m & (opp == o)] = calibrated(m & (opp == o))[0]
            if stats is not None:
                stats[f"v_slope_r{k}"] = b_k
                ok = m.sum() > 2 and V[m].std() > 1e-8 and R[m].std() > 1e-8  # else corrcoef is NaN
                stats[f"v_corr_r{k}"] = float(np.corrcoef(V[m], R[m])[0, 1]) if ok else 0.0
        if stats is not None:
            nz = np.abs(A) > 0
            # var_adv_group uses the inclusive group mean (what trains), whose advantages are shrunk by
            # (n-1)/n; compare var_adv_mc* with the unshrunk leave-one-out variance var_adv_group_loo
            stats["var_adv_group"] = float(A[nz].var()) if nz.any() else 0.0
            stats["var_adv_group_loo"] = float(A_loo[nz].var()) if nz.any() else 0.0
            stats["var_adv_mc"] = float(A_mc.var())
            stats["var_adv_mc_round_opp"] = float(A_mco.var())
            stats["var_R"] = float(R.var())
        if baseline == "mc":
            A = A_mco if v_calib == "round_opp" else A_mc
    elif baseline == "mc":
        raise ValueError("baseline=mc needs decision values (--v_n > 0)")
    std = A[np.abs(A) > 0].std() if np.any(np.abs(A) > 0) else 1.0
    A = A / (std + 1e-6)
    for i, d in enumerate(decisions):
        if d["illegal"]:
            A[i] = -illegal_adv
    return A, R


# ---------------------------------------------------------------- training step
def seq_logprobs(model, batch, pad_id, device):
    """Sum of token log-probs per completion (grad flows), and token counts."""
    import torch

    from training.common import MoveExample, collate, completion_logprobs

    exs = [MoveExample(d["prompt_ids"], d["tokens"]) for d in batch]
    ids, att, rows, cols, tgts = collate(exs, pad_id, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok_lp, _ = completion_logprobs(model, ids, att, rows, cols, tgts)
    n = len(batch)
    seq = torch.zeros(n, device=device).index_add(0, rows, tok_lp)
    cnt = torch.zeros(n, device=device).index_add(0, rows, torch.ones_like(tok_lp))
    return seq, cnt, tok_lp, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="initial policy checkpoint")
    ap.add_argument("--ref", default=None, help="reference policy for KL (default: --model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seeds_per_iter", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--opponents", default="greedy:0.45,teacher:0.45,random:0.1")
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--sigma", type=float, default=20.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--baseline", default="mc", choices=["group", "mc"])
    ap.add_argument("--v_n", type=int, default=8, help="MC rollouts per decision state for V (0 = off)")
    ap.add_argument("--v_me", default="greedy", help="classical policy for the LLM's seat in V rollouts")
    ap.add_argument("--v_opp_model", default="greedy=greedy,teacher=g05,random=random",
                    help="rollout model of each real opponent in V rollouts")
    ap.add_argument("--v_workers", type=int, default=32)
    ap.add_argument("--v_calib", default="round", choices=["round", "round_opp"],
                    help="fit the MC baseline calibration a + b*V per round, or per (round, opponent)")
    ap.add_argument("--grad_clip", type=float, default=2.0)
    ap.add_argument("--mem_frac", type=float, default=0.0,
                    help="cap this process's CUDA memory to this fraction of the device (shared GPUs)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--illegal_adv", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--clip_low", type=float, default=0.2)
    ap.add_argument("--clip_high", type=float, default=0.28)
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--micro_tokens", type=int, default=16384)
    ap.add_argument("--sample_tokens", type=int, default=None,
                    help="max padded prompt tokens per rollout prefill chunk; bounds sampling memory (default "
                         "32768 for async rollouts sharing the trainer's GPU, where sampling overlaps training; "
                         "else 65536). Evals always use 65536: they never overlap training.")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_seeds", default="20000:20150")
    ap.add_argument("--eval_opponents", default="random;greedy;teacher;g05")
    ap.add_argument("--select_opponents", default="random;greedy;teacher",
                    help="dev selection value = mean own score over these (others are only monitored)")
    ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=3_000_000)
    ap.add_argument("--sampler_device", default="cuda:0", help="device for rollout sampler + reference model")
    ap.add_argument("--async_rollouts", action="store_true",
                    help="generate the next batch in a thread while training (one update stale)")
    ap.add_argument("--old_lp", default=None, choices=["trainer", "sampler"],
                    help="log-probs used as PPO 'old' policy (default: trainer if sync, sampler if async)")
    ap.add_argument("--legal_list", action="store_true", help="append the legal-move block to prompts")
    ap.add_argument("--stop_at", default=None,
                    help="local time 'YYYY-mm-dd HH:MM': after the iteration running then, eval, save and exit")
    args = ap.parse_args()
    if args.old_lp is None:
        args.old_lp = "sampler" if args.async_rollouts else "trainer"
    if args.sample_tokens is None:
        shared = args.sampler_device in ("cuda", "cuda:0")  # the trainer runs on "cuda" (= cuda:0)
        args.sample_tokens = 32768 if args.async_rollouts and shared else 65536
    os.makedirs(args.out, exist_ok=True)
    pool = get_context("fork").Pool(args.workers)
    vpool = get_context("fork").Pool(args.v_workers) if args.v_n > 0 else None
    if args.baseline == "mc" and vpool is None:
        raise SystemExit("--baseline mc needs --v_n > 0")
    vcfg = {"me": args.v_me, "n": args.v_n, "alpha": args.alpha, "beta": args.beta, "sigma": args.sigma,
            "workers": args.v_workers, "opp_model": dict(kv.split("=") for kv in args.v_opp_model.split(","))}

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from agents.llm import LLMPlayer
    from evaluation.arena import parse_seeds, play_match, summarize
    from training.common import bucket_batches, save_checkpoint, trainable_param_groups
    from training.patches import apply_fast_kernels, make_triton_autotune_threadsafe

    apply_fast_kernels()
    if args.async_rollouts:  # sampler thread + trainer thread share Triton autotuners
        make_triton_autotune_threadsafe()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    if args.mem_frac > 0:
        for d in sorted({torch.device(device).index or 0, torch.device(args.sampler_device).index or 0}):
            torch.cuda.set_per_process_memory_fraction(args.mem_frac, d)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    sdev = args.sampler_device
    sampler = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(sdev).eval()
    ref = None
    if args.kl > 0:
        ref = AutoModelForCausalLM.from_pretrained(args.ref or args.model, dtype=torch.bfloat16).to(sdev).eval()
    opt = torch.optim.AdamW(trainable_param_groups(model, False, 0.0), lr=args.lr, betas=(0.9, 0.99),
                            eps=1e-8, fused=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    opps = [(o.split(":")[0], float(o.split(":")[1])) for o in args.opponents.split(",")]
    rng = random.Random(args.seed0)
    eval_seeds = parse_seeds(args.eval_seeds)
    stop_ts = time.mktime(time.strptime(args.stop_at, "%Y-%m-%d %H:%M")) if args.stop_at else None

    def sync_sampler():
        with torch.no_grad():
            for ps, pt in zip(sampler.parameters(), model.parameters()):
                ps.copy_(pt, non_blocking=True)
        torch.cuda.synchronize()

    def make_specs():
        nonlocal seed
        specs = []
        for _ in range(args.seeds_per_iter):
            x, acc, opp = rng.random(), 0.0, opps[-1][0]
            for name, p in opps:
                acc += p
                if x < acc:
                    opp = name
                    break
            specs.append((seed, opp, rng.randint(0, 1), args.group))
            seed += 1
        return specs

    def do_rollout(it, specs):
        t = time.time()
        player = LLMPlayer(sampler, tok, mode="raw", temperature=args.temperature, seed=it, max_batch=512,
                           max_tokens=args.sample_tokens, legal_list=args.legal_list)
        timing = {}
        games, decisions = rollout(player, specs, pool, vpool=vpool, vcfg=dict(vcfg, seed=it), timing=timing)
        timing["t_rollout"] = time.time() - t
        return games, decisions, timing

    best = {"value": float("-inf")}

    def run_eval(it):
        t_eval = time.time()
        player = LLMPlayer(sampler, tok, mode="raw", temperature=0.0, max_batch=512, legal_list=args.legal_list)
        out = {"iter": it}
        for opp in args.eval_opponents.split(";"):
            s = summarize(play_match(player, opp, eval_seeds, pool=pool))
            out[f"eval_{opp}_score"] = s["score_a"]
            out[f"eval_{opp}_opp"] = s["score_b"]
            out[f"eval_{opp}_win"] = s["win_a"]
            out[f"eval_{opp}_illegal"] = s["illegal_rate"]
        # model selection on dev seeds: mean own score over the selection opponents (points priority)
        value = float(np.mean([out[f"eval_{o}_score"] for o in args.select_opponents.split(";")]))
        out["select_value"] = value
        if it > 0 and value > best["value"]:
            best["value"] = value
            out["new_best"] = True
            save_checkpoint(model, tok, os.path.join(args.out, "best"))
            save_checkpoint(model, tok, os.path.join(args.out, f"best_it{it:04d}"))  # for weight averaging
        elif it == 0:
            best["value"] = value
        out["t_eval"] = time.time() - t_eval
        print("EVAL", json.dumps(out), flush=True)
        log.write(json.dumps(out) + "\n"); log.flush()
        return out

    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(max_workers=1)
    seed = args.seed0
    run_eval(0)
    ready = do_rollout(0, make_specs())
    for it in range(1, args.iters + 1):
        t0 = time.time()
        games, decisions, roll_timing = ready
        # no rollout for an iteration that will not run (the last one, or past --stop_at)
        last = it == args.iters or (stop_ts is not None and time.time() > stop_ts)
        future = executor.submit(do_rollout, it, make_specs()) if args.async_rollouts and not last else None
        bstats = {}
        A, R = compute_advantages(games, decisions, args.alpha, args.sigma, args.beta, args.gamma, args.illegal_adv,
                                  baseline=args.baseline, stats=bstats, v_calib=args.v_calib)
        for d, a in zip(decisions, A):
            d["adv"] = float(a)
        train = [d for d in decisions if d["adv"] != 0.0]

        # old log-probs (trainer recompute, or the sampler's behaviour log-probs) and reference log-probs
        t_ref = time.time()
        model.eval()
        with torch.no_grad():
            for mb in bucket_batches([_Ex(d) for d in train], args.micro_tokens, 1024, shuffle=False):
                batch = [train[i] for i in mb]
                if args.old_lp == "trainer":
                    seq, cnt, tok_lp, rows = seq_logprobs(model, batch, pad_id, device)
                    for d, s_, c in zip(batch, seq.tolist(), cnt.tolist()):
                        d["old_lp"], d["n_tok"] = s_, c
                else:
                    for d in batch:
                        d["old_lp"], d["n_tok"] = d["behav_lp"], len(d["tokens"])
                if ref is not None:
                    seq_r, _, tok_r, rows = seq_logprobs(ref, batch, pad_id, sdev)
                    tl = tok_r.tolist()
                    rl = rows.tolist()
                    per = defaultdict(list)
                    for r_, v in zip(rl, tl):
                        per[r_].append(v)
                    for j, d in enumerate(batch):
                        d["ref_tok_lp"] = per[j]
        model.train()
        t_ref = time.time() - t_ref

        # PPO-clip update over `minibatches` optimizer steps
        t_upd = time.time()
        order = list(range(len(train)))
        rng.shuffle(order)
        stats = defaultdict(float)
        acc = torch.zeros(4, device=device)  # clipfrac, ratio_dev, neg_lp_tok, kl sums: one sync per iteration
        n_mb = max(1, args.minibatches)
        per_mb = (len(order) + n_mb - 1) // n_mb
        for m in range(n_mb):
            idx = order[m * per_mb:(m + 1) * per_mb]
            if not idx:
                continue
            sub = [train[i] for i in idx]
            for mb in bucket_batches([_Ex(d) for d in sub], args.micro_tokens, 1024, shuffle=False):
                batch = [sub[i] for i in mb]
                seq, cnt, tok_lp, rows = seq_logprobs(model, batch, pad_id, device)
                adv = torch.tensor([d["adv"] for d in batch], device=device)
                old = torch.tensor([d["old_lp"] for d in batch], device=device)
                log_ratio = (seq - old) / cnt
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - args.clip_low, 1 + args.clip_high)
                pg = -torch.minimum(ratio * adv, clipped * adv)
                loss = pg.sum() / len(sub)
                if ref is not None:
                    ref_lp = torch.tensor([v for d in batch for v in d["ref_tok_lp"]], device=device)
                    assert len(ref_lp) == len(tok_lp)
                    delta = ref_lp - tok_lp
                    k3 = (delta.exp() - delta - 1)
                    kl_seq = torch.zeros(len(batch), device=device).index_add(0, rows, k3) / cnt
                    loss = loss + args.kl * kl_seq.sum() / len(sub)
                    acc[3] += kl_seq.detach().sum()
                loss.backward()
                with torch.no_grad():
                    acc[0] += ((ratio - clipped).abs() > 1e-6).float().sum()
                    acc[1] += (ratio - 1).abs().sum()
                    acc[2] += (-(seq / cnt)).sum()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            stats["gnorm"] += gn / n_mb
            opt.step()
            opt.zero_grad(set_to_none=True)
        stats.update(zip(("clipfrac", "ratio_dev", "neg_lp_tok", "kl"), acc.tolist()))
        t_upd = time.time() - t_upd
        t_wait = time.time()
        if future is not None:
            ready = future.result()
        t_wait = time.time() - t_wait
        sync_sampler()
        if future is None:
            ready = None  # generated after logging/eval below

        # logging
        n_tr = max(1, len(train))
        by_opp = defaultdict(list)
        for g in games:
            by_opp[g["opp"]].append((g["final"][g["seat"]], g["final"][1 - g["seat"]],
                                     1.0 if g["winners"] == [g["seat"]] else 0.5 if len(g["winners"]) == 2 else 0.0))
        rec = {"iter": it, "games": len(games), "decisions": len(decisions), "trained": len(train),
               "illegal": float(np.mean([d["illegal"] for d in decisions])), "R_mean": float(R.mean()),
               "clipfrac": stats["clipfrac"] / n_tr, "ratio_dev": stats["ratio_dev"] / n_tr,
               "entropy_proxy": stats["neg_lp_tok"] / n_tr, "kl": stats["kl"] / n_tr, "gnorm": stats["gnorm"],
               **roll_timing, "t_ref": t_ref, "t_update": t_upd, "t_wait_rollout": t_wait,
               "t_train": time.time() - t0,
               "peak_alloc_gb": torch.cuda.max_memory_allocated(device) / 2**30,
               "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30, **bstats}
        for opp, v in by_opp.items():
            v = np.array(v)
            rec[f"{opp}_score"], rec[f"{opp}_opp"], rec[f"{opp}_win"] = (float(x) for x in v.mean(0))
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.cuda.reset_peak_memory_stats(device)  # peaks are per logged iteration (incl. eval, sync rollout)
        if it % args.eval_every == 0:
            run_eval(it)
        if it % args.save_every == 0 or it == args.iters:
            save_checkpoint(model, tok, os.path.join(args.out, "last"))
        if stop_ts is not None and time.time() > stop_ts and it < args.iters:
            if it % args.eval_every != 0:
                run_eval(it)
            if it % args.save_every != 0:
                save_checkpoint(model, tok, os.path.join(args.out, "last"))
            print(f"stop_at {args.stop_at} reached after iteration {it}", flush=True)
            break
        if ready is None and it < args.iters:
            ready = do_rollout(it, make_specs())
    executor.shutdown()
    pool.close()
    if vpool is not None:
        vpool.close()


class _Ex:
    """Adapter so bucket_batches can size RL decisions like MoveExamples."""

    def __init__(self, d):
        self.prompt = d["prompt_ids"]
        self.completion = d["tokens"]


if __name__ == "__main__":
    main()
