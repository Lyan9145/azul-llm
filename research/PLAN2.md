# Azul post-training, round 2: where the remaining points are, and a plan

Written 2026-11-30 / 2026-12-01 (ps clock).
- The probes ran on ps CPUs only.
- The MC-DAgger pilot (§4) ran on GPU 0, which the user allowed for testing.
- Probe code is in `research/probes/`. Raw logs are in `~/data/azul-llm/tmp/probe/out/` and `~/data/azul-llm/logs/mcd1_*` on ps.

---

## 0. Summary

The final model (rl2) scores **66.5 / 64.3 / 52.4** own points vs random / greedy / teacher (test seeds).

**Measured headroom.** All numbers are on the same deals as rl2.

| lever | vs random | vs greedy | vs teacher | vs held-out g05 |
|---|---|---|---|---|
| general planning: MC search with an approximate opponent model | ≈ 0 | **+20** (82.0 vs 62.3) | +4 (56.4 vs 52.3) | **+13** (75.5 vs 62.9) |
| exploiting the exact (deterministic) opponent, on top of that | — | +6 more (89.5) | **+13 more** (69.8 vs 51.9) | — |
| game-end timing: random cannot end the game | **+15** (81.5 vs 66.7) | costs 15 if applied blindly | — | — |

What the probes and pilot show:
- **The current teacher has nothing left to give.**
  - rl2 already outscores it vs random and greedy, and is within 1 point vs teacher.
  - Deeper or wider versions of it do not score more own points.
- **The headroom is large, but it sits in search, not in the policy.**
  - The MC agent re-plans every move with 100 rollouts.
  - It wins through multi-round planning: more columns and colour sets, fewer wasted tiles, and a faster engine in rounds 4–5.
- **Distilling that search into the 0.8B policy captured only a sliver** (pilot, §4).
  - One round of MC-teacher DAgger (50k states) gave about +2 to +3 own points vs greedy-like opponents (significant vs held-out g05), and nothing vs teacher, minimax2 or random.
  - Held-out agreement with the MC labels never rose above the starting 50%.
- **The objective matters.**
  - The RL reward (own − 0.5·opp + win bonus) favours blocking over scoring.
  - The same MC agent scores +4 to +6 more own points with an own-points-only objective, but wins less.
- **RL stalled for optimisation reasons, not for lack of signal** (§3).
  - The steps were tiny.
  - Credit was assigned per round.
  - The baseline is exact only in round 1.

**Plan (§5), in order:**
1. RL v3: own-points reward (your decision), per-move baselines from CPU rollouts, bigger and faster batches.
2. Game-end control vs random (your decision).
3. Better MC distillation in the background: soft targets, more rollouts, more rounds.
4. Held-out opponents in every evaluation.

Exploiting the exact opponents is a separate decision (§6).

---

## 1. Where rl2's points come from (test games, `research/probes/decompose.py`)

| rl2 vs | own score | = wall placements | − floor penalty | + end bonus (rows / cols / colour sets) | game ended by rl2 |
|---|---|---|---|---|---|
| random | 66.5 | 66.9 | 13.0 | 12.7 (1.75 / 0.88 / 0.30) | 99% |
| greedy | 64.3 | 66.3 | 13.3 | 11.2 (1.68 / 0.87 / 0.17) | 95% |
| teacher | 52.4 | 58.4 | 13.5 | 7.5 (1.31 / 0.60 / 0.07) | 89% |

- **Every game ends in round 5**, against every opponent: the average is 5.00–5.06 rounds.
- **Net points per round rise steadily.** Against random they are 3.7, 7.5, 11.0, 14.0, 16.6 for rounds 1–5. A sixth round would be worth roughly another 18 points, but only random lets the game run that long.
- **RL improved all three components over DAgger:**
  - placements +0.6 to +1.6;
  - floor penalty about −1.7;
  - bonus +1 to +2.5.
- **There is still room in each component:**
  - **Floor:** about 7 tiles and 13 points lost per game, even vs random.
  - **Bonuses:** only 0.9 columns and 0.3 colour sets per game vs random.

## 2. Probes: how many points are available? (calibration seeds 30000–30099, 200 games per cell)

All agents played on the same deals. rl2 is the final model, with raw decoding at T = 0.

| agent | vs random | vs greedy | vs teacher: own / opp / win | vs g05 (held out) | vs minimax2 (held out) |
|---|---|---|---|---|---|
| teacher (depth-3 search) | 62.5 | 59.2 | 52.1 / 52.1 / 50% | 60.5 | 45.8 |
| **rl2 (final LLM)** | **66.7** | **62.3** | **52.3 / 49.1 / 53%** | **62.9** | **47.0** |
| MC, greedy rollouts, objective own − 0.5·opp + 5·win | 64.7 | 83.8 | 48.5 / 42.4 / 61% | 75.5 | 45.8 (opp 19.9) |
| MC, greedy rollouts, own points only | | **89.5** | 54.7 / 55.1 / 48% | | |
| MC, g05 rollouts, own − 0.5·opp + 5·win | | 77.8 | 49.9 / 40.5 / 72% | | |
| MC, g05 rollouts, own points only | | 82.0 | **56.4** / 53.4 / 55% | | |
| teacher + "no full row of my own before round 7" | **81.5** (6.5 rounds) | | | | |
| teacher + "no full row before round 6" | 75.6 (5.9 rounds) | 44.7 | | | |
| *seeds 30000–30049 only (100 games):* teacher | | | 52.7 / 52.7 / 50% | | |
| *seeds 30000–30049 only:* rl2 | | | 51.9 / 49.3 / 53% | | |
| *seeds 30000–30049 only:* MC, rollouts greedy (ours) vs **teacher (theirs)**, n = 8, own points only | | | **69.8** / 60.9 / 66% | | |
| *seeds 30000–30049 only:* MC, rollouts greedy (ours) vs **teacher (theirs)**, n = 8, own − 0.5·opp + 5·win | | | 66.0 / 41.1 / 94% | | |

The agents in this table:
- **MC agent** (`research/probes/probe_agents.py`, spec `mcroll`):
  - It takes the teacher's top 6 moves. Each is followed by 16 full-game rollouts with classical policies: greedy, or g05 = 1-ply search with α = 0.5 and partial-line credit.
  - Before any rollout, the bag is reshuffled. The bag order is the only hidden information; bag and lid contents are public in real Azul. The same shuffles are used for every candidate.
  - It takes about 1.5 CPU-s per move.
  - The rows marked "teacher (theirs)" model the real opponent exactly, at 10–45 CPU-s per move.
- **g05 and minimax2** are never used in training.

Reading:
- **Search beats the LLM by a wide margin against non-blocking opponents.**
  - About +20 to +27 vs greedy.
  - About +13 vs held-out g05.
  - Exact modelling of greedy explains only about 6 of these points: with a wrong rollout model (g05), the agent still gets 77.8 vs greedy.
- **Against blocking opponents, general search helps little (+4 vs teacher). An exact opponent model helps a lot (+18 vs teacher).** The evaluation opponents are fixed deterministic programs, so a best response to them is worth far more than general strength.
- **Own-points-only beats the RL objective on own points**, against every opponent tested: +6 vs teacher and +6 vs greedy. It wins less vs teacher, 48–55% against 61–72%.

Where the extra points come from (same seeds, `decompose.py --seeds 30000:30100`):

| agent | own | wall placements | floor penalty (tiles) | bonus: cols / colour sets | net points, rounds 4 and 5 |
|---|---|---|---|---|---|
| rl2 vs greedy | 62.3 | 64.7 | −13.8 (7.2) | 11.4: 0.93 / 0.18 | 13.6, 16.7 |
| MC own-only vs greedy | 89.5 | 75.9 | −8.9 (4.6) | 22.5: 1.66 / 0.68 | 17.6, 23.7 |
| rl2 vs teacher | 52.3 | 58.0 | −13.8 (8.2) | 8.0: 0.67 / 0.07 | 12.1, 14.2 |
| MC g05 own-only vs teacher | 56.4 | 58.3 | −12.3 (7.9) | 10.4: 1.00 / 0.06 | 13.0, 16.5 |
| rl2 vs random | 66.7 | 66.4 | −12.6 (6.7) | 12.8: 0.88 / 0.32 | 14.1, 16.5 |
| teacher, no full row before round 7, vs random | 81.5 | 78.5 | −23.0 (12.3) | 26.0: 1.66 / 1.09 | (game runs to round 6–8) |

Reading:
- **Search wins through multi-round planning.** It completes more columns and colour sets, wastes fewer tiles, and has a faster engine in rounds 4–5. The round-limited teacher could not teach these skills.
- **The delaying teacher still pays a 23-point floor penalty vs random**, because its avoidance rule is crude. A better delaying policy should score more than 81.5.

## 3. Why RL stalled (rl1/rl2 logs)
- **The trust region never bound.**
  - The mean |ratio − 1| per update was 0.003–0.004.
  - The clip fraction was ≤ 0.0003.
- **Every step was capped by the gradient clip.** The pre-clip gradient norm was 1.0–1.5, against a clip of 1.0, at lr 1e-6.
- **The policy stopped moving.**
  - KL to the DAgger reference stayed at 0.06–0.08 throughout rl2.
  - The dev own score peaked at rl2 iteration 50.
- **Credit assignment is coarse.**
  - All ~5 LLM moves of a round share one return.
  - The seed-group baseline removes deal luck exactly only in round 1. In later rounds it compares games whose boards have already diverged, so earlier decisions add noise to every later advantage.
- **Throughput was low.** There were 128 games per iteration, and rollouts took 85–100 s each, CPU-bound at load 200+. The CPU is now nearly idle, at load ≈ 10–20 on 224 cores.

## 4. Pilot: one round of MC-teacher DAgger from rl2 (GPU 0)
- **States.** rl2 played 1,800 games (seeds from 4,000,000) at T = 0 and T = 1: 800 vs greedy, 800 vs teacher, 200 vs random. That gave **49,755 student decision states** (`research/probes/mc_dagger.py collect`).
- **Labels** (`mc_dagger.py label`, about 19 min on 56 cores):
  - Own-points MC: candidates are the teacher's top 6 plus rl2's own move, with 16 rollouts each.
  - Rollout policies per real opponent (our seat / their seat):
    - greedy: greedy / greedy;
    - teacher: g05 / g05;
    - random: greedy / random.
  - rl2's move is kept when MC rates it within 1 point of the best.
  - rl2's move was the MC argmax in **37%** of states, and was kept as the label in 51%.
  - MC-estimated regret of rl2's move:
    - mean 4.5 points vs greedy, 3.8 vs teacher, 3.0 vs random;
    - largest in round 1 (5.5–6.2), smallest in round 5 (1.7–2.5).
    - This overstates real mistakes, because the values assume our seat continues greedily.
- **Fine-tune.** rl2 → `ckpt/mcd1`: 44.8k examples, 2 epochs at lr 1e-5, 47 min.
  - On the held-out 10% of seeds, validation loss fell from 0.79 to 0.30 within 100 steps, then stayed flat.
  - Decoded agreement with the labels stayed at 0.48–0.50 (0.50 before training). Agreement with the MC best rose only from 0.45 to 0.49.
- **Eval.** Calibration seeds 30000–30199, 400 games per opponent, paired with rl2 on the same games (`evaluation/compare.py`):

| mcd1 − rl2 | vs random | vs greedy | vs teacher | vs g05 (held out) | vs minimax2 (held out) |
|---|---|---|---|---|---|
| Δ own [95% CI] | +0.5 [−1.6, +2.7] | +2.0 [−0.1, +4.1] | −0.1 [−1.8, +1.5] | **+3.2 [+1.3, +5.0]** | +0.7 [−1.1, +2.5] |
| Δ opponent score | +0.1 | +3.3 | +1.7 | +2.9 | +3.8 |
| Δ win (pts) | 0 | −0.4 | −4.6 [−11.6, +2.2] | +0.4 | −3.1 |
| mcd1 own score | 67.5 | 65.7 | 52.6 | 65.9 | 47.1 |

Reading:
- **There is a small, real gain against greedy-like opponents**, including the held-out g05. Nothing changed against blocking opponents or random.
- **Opponents score 2–4 points more.** The own-only labels block less.
- **Only a small part of the measured MC headroom was absorbed:** about a tenth vs greedy (+2 of +20–27), a quarter vs g05 (+3 of +13), and none vs teacher. At this data size, the noisy argmax labels are mostly unlearnable:
  - flat held-out agreement;
  - with 16 rollouts, candidates within about 2–3 points can't be told apart.
- **Imitating per-move search is therefore not the cheap path to the big numbers.** It needs far more and cleaner data (soft targets, more rollouts), and the policy may still not hold multi-round plans without search.

After the pilot I started a test of RL with an own-points-only reward from rl2 on GPU 0. I stopped it within a minute, before it trained, because other users' new jobs had taken GPU 0 down to about 16 GB free, and RL needs 20–24 GB. It has no results.

## 5. Plan

### Step 1: RL v3 (main lever)
- **Start** from rl2. Use mcd1 instead only if a dev/test check confirms it is not worse on own points.
- **Reward.** Own points only (α = 0, β = 0) if you choose option A in §6; otherwise α = 0.25. Training stays against fixed opponents only, so collusion is impossible.
- **Per-move baseline from CPU rollouts.** For each LLM decision state, V(s) is the mean own-points-to-go over 8 classical rollouts (the MC machinery from §2). Use A = R − V(s) per move, with a per-round linear calibration of V.
  - This is still unbiased, because V is only a baseline.
  - It removes most of the board-divergence noise from rounds 2–5.
  - The cost is about 25 s of CPU per iteration on 32 workers, overlapped with training.
- **Update size and throughput.**
  - lr 2e-6, gradient clip 2.0.
  - 256 games per iteration (32 seeds × 8), with 32 CPU workers.
  - KL 0.01 to the starting checkpoint.
- **Selection.**
  - 300 dev seeds, including random.
  - Select on mean own score over random, greedy and teacher.
  - Average the weights of the last 2–3 dev-best checkpoints.
- **Gate.** Before the long run, compare 40 iterations with and without the new baseline from the same start. The dev own-score slope should be clearly better than rl2's plateau.
- **Cost.** One GPU with at least 24 GB free, for about 1.5 h for the gate and 6–10 h for the run.

### Step 2: game-end control vs random (if in scope, §6)
- **SFT labels for states vs random from round 4 on**, from an end-aware labeller:
  - MC whose rollouts play our seat with a "no full row of my own before round 7" penalty and the opponent with random;
  - or the end-aware teacher itself (81.5 vs random).
- **Then RL** with random's share raised to about 20%.
- **Condition.** The policy must delay only when the opponent cannot end the game. The opponent's board shows this.
- **Guard.** Paired evals must show no loss vs greedy, teacher, g05 and minimax2.
- **Expected:** +8 to +15 vs random.

### Step 3: MC distillation v2 (background, CPU-heavy, cheap on GPU)
- **Soft targets.** Use all candidate values: a softmax with temperature ≈ 2 points over the candidates, and cross-entropy on each candidate's sequence log-prob. A small `train_sft.py` extension.
- **More rollouts in close calls.** n = 64 where the top two candidates are within 2 points.
- **Student candidates.** Add the student's top 3 sampled moves to the candidate set.
- **More data.** 3 more rounds of about 50k states, aggregated.
- **Continue only if** the round-2 paired gain over mcd1 is significant on own points.

### Step 4: evaluation protocol (no extra cost)
- **Held-out opponents.** Report g05 and minimax2 next to random, greedy and teacher in every eval. A gain vs greedy or teacher that doesn't show vs them is exploitation of the training opponents.
- **Test seeds** (10000–10499) are run only for final candidates. Paired deltas with bootstrap CIs, as before.

### Not recommended now
- **Legal-move list.** It was worth +1 to +1.6 at SFT, but needs a re-run from SFT.
- **LLM plus search at test time.** The LLM proposes moves and MC rollouts choose. It would very likely add tens of points vs greedy (the MC agent alone gets 82–90), but it is a different agent from "the post-trained LLM"; report it separately if wanted.

## 6. Decisions for the user
1. **Reward and selection objective.**
   - Option A: own points only (α = 0, no win bonus). Expected: more own points, opponents also score more, and a lower win rate vs teacher.
   - Option B: keep α = 0.5 and the win bonus (more wins, fewer own points).
   - Option C: an intermediate α = 0.25.
2. **Game-end control vs random.** In scope or not?
   - Pro: it is real Azul strategy under an own-points objective, and worth about +15 vs random.
   - Con: it only helps against opponents that cannot end the game.
3. **Exploiting the fixed opponents.** Search with an exact model of the teacher scores 69.8 vs teacher, against 56.4 with a generic model.
   - Should training aim at best responses to the specific greedy and teacher programs? Options: MC labels with exact opponent models, or more RL against them.
   - Or should it aim at general strength, measured by held-out opponents?
   - Recommendation: general strength first. Report exact-opponent gains separately if pursued.
4. **GPU.** GPU 0 now has only about 16 GB free because of other users' jobs. RL needs 20–24 GB. Step 1 needs one GPU with at least 24 GB free: 1.5 h for the gate, then 6–10 h.
