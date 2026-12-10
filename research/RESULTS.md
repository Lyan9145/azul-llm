# Azul post-training: results log

## Summary
Qwen3.5-0.8B-Base, post-trained by SFT → DAgger → RL. The table gives own score per game on test seeds (1000 games per cell, raw decoding).

| | vs random | vs greedy | vs teacher (win %) |
|---|---|---|---|
| base model | 2.8 | 1.0 | 0.7 (0%) |
| base model, legal-move masking | 14.7 | 9.2 | 6.3 (0.2%) |
| SFT (teacher distillation) | 60.7 | 58.7 | 48.9 (37.6%) |
| SFT + DAgger + RL (round 1 final, rl2) | 66.5 | 64.3 | 52.4 (60.1%) |
| + RL v3, per-move MC baseline (round 2, rl3) | 71.4 | 71.5 | 61.3 (79.6%) |
| + game-end control: self-masked DAgger + RL (round 2, rl4) | 85.8 | 72.3 | 62.2 (76.2%) |
| **+ RL continuation at lr 1e-6 (round 2, rl6b; final)** | **91.8** | **73.4** | **61.2 (76.3%)** |
| teacher (depth-3 search) | 63.0 | 60.9 | 53.4 (50%) |

The final model outscores the teacher it was distilled from against random and greedy. Head-to-head it beats the teacher in 60% of games, 52.4 to 48.3. RL accounts for +5.5 / +5.5 / +3.5 own points over DAgger, with every paired CI excluding 0. Round 2's RL v3 adds +4.9 / +7.1 / +8.6 over rl2, and +6.6 / +7.5 vs the held-out g05 and minimax2 (section "Round 2, step 1"). Step 2 teaches it not to end the game early against random, which cannot end it: +14.3 vs random, with own score level or higher against every other opponent (section "Round 2, step 2"). A further 110 RL iterations (rl6b) add +6.1 vs random and are flat elsewhere, though possibly about −1 vs teacher (section "Round 2, after step 3").

![score panels](figures/score_panels.png)
![RL dev curves](figures/rl_curves.png)

Every number comes from `evaluation/` on ps. The protocol is in `research/PLAN.md` §10:
- test seeds 10000–10499, each played twice with seats swapped (1000 games per matchup);
- 95% bootstrap CIs, resampling seeds;
- **headline metric: own score**, because the user asked us to prioritise points; win rate is reported too;
- **raw** = free generation, where an illegal move is counted and replaced by a random legal move;
- **constrained** = decoding masked to legal moves.

## Decisions taken while running the plan
- **Points priority (user):**
  - RL reward is `[(own gain) − 0.5·(opponent gain)]/20 + 0.25·win`, as reward-to-go per round.
  - Model selection uses dev-seed own score.
  - Training is only against fixed opponents, never live self-play, so the own-score term can't be inflated by collusion.
- **Teacher:** depth-3 paranoid search inside the round, alpha = 0.5, partial-line weight 0.5 (`agents/classical.py`, preset `teacher`). It was chosen on calibration seeds 30000–30099 against greedy, minimax2 and other teacher candidates. Depth-4 and wider variants were not clearly stronger (56–58% vs the teacher, CIs reaching 50%).
- **Interface:** perspective-normalised board text of 257–319 tokens. The output is a move string such as `F3 yellow 2`. No chain-of-thought and no legal-move list (user: "try and see" later).
- **Engineering:**
  - A fast pure-Python simulator, cross-checked move by move against `AzulEnv`.
  - Lockstep batched games, with a process pool for the classical agents.
  - A flash-linear-attention causal-conv patch: 10.9k → 13.4k train tok/s.
  - The LM head runs only at the move positions; length-bucketed micro-batches.
  - Left-padding correctness was checked in fp32: max |Δ log-prob| 0.004.

## Baselines (test seeds, 1000 games per cell; base-model few-shot rows: 300 games)

| Agent | illegal % (raw) | vs random: own score [95% CI] vs opp / win % | vs greedy | vs teacher |
|---|---|---|---|---|
| random | 0.0 | 3.2 [3.0, 3.5] vs 3.1 / 50.1 | 1.0 [0.8, 1.1] vs 52.4 / 0.0 | 0.7 [0.6, 0.9] vs 62.8 / 0.0 |
| greedy | 0.0 | 52.9 [51.8, 54.0] vs 0.9 / 99.9 | 48.5 [47.5, 49.5] vs 48.5 / 50.0 | 40.3 [39.4, 41.1] vs 60.9 / 13.5 |
| minimax2 | 0.0 | 45.4 [44.5, 46.5] vs 0.5 / 99.9 | 39.8 [38.7, 40.8] vs 33.0 / 64.0 | 27.7 [27.0, 28.5] vs 44.7 / 15.8 |
| teacher | 0.0 | 63.0 [62.0, 64.0] vs 0.8 / 100.0 | 60.9 [59.9, 61.9] vs 40.3 / 86.5 | 53.4 [52.5, 54.2] vs 53.4 / 50.0 |
| base, zero-shot, raw | 100.0 | 2.8 [2.5, 3.0] vs 2.8 / 51.4 | 1.0 [0.8, 1.1] vs 51.4 / 0.0 | 0.7 [0.6, 0.8] vs 62.7 / 0.0 |
| base, zero-shot, constrained | 0.0 | 14.7 [13.9, 15.5] vs 1.6 / 87.6 | 9.2 [8.6, 9.8] vs 51.8 / 1.5 | 6.3 [5.8, 6.7] vs 61.0 / 0.2 |
| base, 3-shot + rules, raw | 90.4 | 3.6 [3.1, 4.2] vs 2.2 / 60.2 | 1.5 [1.2, 1.8] vs 51.0 / 0.3 | 1.2 [0.9, 1.4] vs 62.4 / 0.0 |
| base, 3-shot + rules, constrained | 0.0 | 12.5 [11.2, 13.7] vs 2.0 / 80.5 | 8.3 [7.2, 9.4] vs 51.9 / 1.3 | 6.3 [5.6, 7.2] vs 60.6 / 0.3 |

Reading:
- **The base model can't play.** Without constraints it almost never writes a legal move: 90–100% illegal, scoring like random.
- **Masking its output to legal moves only lifts it to 8–15 points**, far below even greedy.

## Post-trained models
Same protocol and seeds as the baselines (1000 games per cell, T = 0).

| Agent | illegal % (raw) | vs random: own score [95% CI] vs opp / win % | vs greedy | vs teacher |
|---|---|---|---|---|
| SFT, epoch 1 of 1.5, raw | 0.05 | 59.3 [58.3, 60.3] vs 0.8 / 100.0 | 56.7 [55.7, 57.6] vs 44.8 / 73.7 | 46.1 [45.3, 46.9] vs 55.5 / 31.4 |
| SFT, epoch 1 of 1.5, constrained | 0.00 | 58.8 [57.9, 59.7] vs 0.8 / 100.0 | 56.9 [56.0, 57.9] vs 44.8 / 74.2 | 46.2 [45.4, 47.0] vs 55.6 / 31.5 |
| **SFT final (1.5 epochs), raw** | 0.03 | **60.7** [59.8, 61.6] vs 0.8 / 100.0 | **58.7** [57.8, 59.6] vs 41.7 / 81.9 | **48.9** [48.0, 49.7] vs 54.7 / 37.6 |
| SFT final (1.5 epochs), constrained | 0.00 | 61.4 [60.5, 62.3] vs 0.7 / 100.0 | 58.7 [57.9, 59.6] vs 41.7 / 82.2 | 48.8 [47.9, 49.6] vs 54.5 / 37.1 |
| SFT + DAgger (1 round), raw | 0.02 | 61.0 [60.1, 61.9] vs 0.7 / 100.0 | 58.8 [57.8, 59.8] vs 41.0 / 83.0 | 48.9 [48.1, 49.7] vs 53.6 / 39.2 |
| SFT + DAgger (1 round), constrained | 0.00 | 61.5 [60.6, 62.6] vs 0.7 / 100.0 | 58.8 [57.8, 59.8] vs 41.1 / 82.2 | 49.0 [48.2, 49.8] vs 53.3 / 40.3 |
| **SFT + DAgger + RL (rl1: 150 iterations, best dev checkpoint = iteration 140), raw** | 0.01 | **65.4** [64.5, 66.5] vs 0.7 / 100.0 | **63.3** [62.4, 64.2] vs 37.9 / 91.8 | **51.4** [50.6, 52.3] vs 47.6 / **58.9** |
| **SFT + DAgger + RL continued (rl2: 81 more iterations from rl1's last weights, best dev checkpoint = rl2 iteration 50), raw** | 0.00 | **66.5** [65.5, 67.6] vs 0.8 / 100.0 | **64.3** [63.3, 65.2] vs 38.4 / 91.6 | **52.4** [51.6, 53.3] vs 48.3 / **60.1** |

Reading:
- **SFT alone** (teacher distillation, 333k positions, 1.5 epochs) lifts own score:
  - vs greedy: from 1.0 (raw base) or 9.2 (constrained base) to **58.7**;
  - vs teacher: from 0.7 / 6.3 to **48.9**.
- **The last half-epoch** added +2.0 vs greedy and +2.8 vs teacher. Validation agreement with the teacher's move rose from 0.60 to 0.67.
- **The SFT student beats greedy** on every axis: 58.7 vs greedy's 48.5 in greedy self-play (winning 82%), and 48.9 vs greedy's 40.3 against the teacher. It is about 4.5 points short of the teacher itself (53.4).
- **DAgger** (one round: 66.8k student-visited states labelled by the teacher, mixed with 120k SFT positions, 1 epoch at lr 1e-5):
  - own score is unchanged within CIs (+0.1 to +0.3);
  - win rate vs teacher is +1.6 points, and the teacher's score against it is about 1 point lower;
  - so the student's own state distribution was not a major source of error at this scale.
- **RL** (outcome reward, points-weighted) adds a further +2.5 to +4.5 own points against every opponent.
  - The RL policy **outscores its teacher** against random (65.4 vs 63.0) and greedy (63.3 vs 60.9).
  - Head-to-head it **beats the teacher in 58.9% of games**, 51.4 to 47.6 points.
- **Continuing RL (rl2)** for another 81 iterations, until the GPU deadline, added about +1 own point against each opponent.
  - Only the vs-teacher gain is significant on its own: +1.0 [0.1, 2.0].
  - The final model scores 66.5 / 64.3 / 52.4 and beats the teacher in 60.1% of games.
- **It writes legal moves essentially always.** Constrained decoding adds nothing.
  - The teacher scores 53.4 against itself, and the final model 52.4 against the teacher.
  - So the remaining difference is decision quality, not format.

### Paired differences (same seeds and seats; 95% bootstrap CI over seeds; `evaluation/compare.py`)
| Comparison (raw decoding) | vs random: Δ own | vs greedy: Δ own / Δ opp / Δ win | vs teacher: Δ own / Δ opp / Δ win |
|---|---|---|---|
| SFT − base (raw) | +57.9 [57.0, 58.9] | +57.8 [56.8, 58.7] / −9.7 / +81.9 pts | +48.2 [47.3, 49.0] / −8.0 / +37.6 pts |
| SFT − base (constrained decoding) | +46.0 [44.8, 47.3] | +49.5 [48.3, 50.6] / −10.1 / +80.5 pts | +42.6 [41.7, 43.5] / −6.3 / +37.5 pts |
| DAgger − SFT | +0.3 [−0.9, 1.5] | +0.1 [−0.9, 1.2] / −0.7 / +1.1 pts | +0.1 [−0.9, 1.0] / −1.0 / +1.6 pts |
| **RL − DAgger** | **+4.4 [3.1, 5.7]** | **+4.5 [3.3, 5.7]** / −3.1 / +8.9 pts | **+2.5 [1.5, 3.4]** / −6.1 / **+19.7 pts** |
| RL − SFT | +4.7 [3.4, 6.0] | +4.6 [3.4, 5.8] / −3.8 / +10.0 pts | +2.5 [1.5, 3.5] / −7.1 / +21.2 pts |
| RL continued (rl2) − rl1 | +1.1 [−0.3, 2.5] | +1.0 [−0.1, 2.0] / +0.6 / −0.2 pts | +1.0 [0.1, 2.0] / +0.7 / +1.2 pts |
| **RL continued (rl2) − DAgger** | **+5.5 [4.1, 7.0]** | **+5.5 [4.3, 6.6]** / −2.6 / +8.7 pts | **+3.5 [2.4, 4.6]** / −5.3 / **+20.8 pts** |
| RL continued (rl2) − SFT | +5.8 [4.4, 7.2] | +5.6 [4.4, 6.8] / −3.3 / +9.8 pts | +3.6 [2.5, 4.6] / −6.4 / +22.4 pts |
| **final (rl2) − base (raw)** | **+63.7 [62.7, 64.8]** | **+63.3 [62.4, 64.3]** / −12.9 / +91.6 pts | **+51.7 [50.9, 52.5]** / −14.3 / +60.1 pts |

### RL run rl1 (dev seeds 20000–20099, 200 games per opponent per eval point, T = 0)
| iteration | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 150 |
|---|---|---|---|---|---|---|---|---|---|
| own score vs greedy | 58.1 | 58.5 | 62.3 | 62.1 | 61.5 | 61.1 | 62.6 | 62.8 | 62.6 |
| own score vs teacher | 48.7 | 49.3 | 49.1 | 50.4 | 49.7 | 49.7 | 49.4 | 51.2 | 50.5 |
| win % vs teacher | 38.5 | 39.8 | 46.5 | 49.7 | 53.7 | 52.2 | 52.5 | 54.7 | 52.8 |

Settings:
- reward `[Δown − 0.5·Δopp]/20 + 0.25·win` as round-level reward-to-go, with a group baseline over 8 games that share a deal seed;
- opponents greedy 45% / teacher 45% / random 10%;
- PPO-clip on a length-normalised sequence ratio, lr 1e-6, KL 0.01 to the DAgger policy, async rollouts (1 update stale);
- about 110 s per iteration (128 games, ~3.5k decisions).

Over training, KL to the reference grew from 0.0001 to 0.11, and the mean per-token NLL of sampled moves fell from 0.12 to 0.074. The PPO ratio was never clipped, so the update size was set by the lr, not by the trust region.

### RL run rl2 (continuation; same settings, new rollout seeds, `--stop_at` set by the GPU deadline)
rl2 starts from rl1's *last* weights (iteration 150, not the selected 140) and keeps the DAgger policy as the KL reference. It ran 81 iterations before `--stop_at` ended it.

| rl2 iteration | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 81 (stop) |
|---|---|---|---|---|---|---|---|---|---|---|
| own score vs greedy | 62.6 | 63.2 | 63.6 | 63.9 | 63.8 | 64.4 | 63.8 | 62.7 | 62.6 | 62.6 |
| own score vs teacher | 50.5 | 50.9 | 52.1 | 51.9 | 51.8 | 52.4 | 51.4 | 52.2 | 51.4 | 51.3 |
| win % vs teacher | 52.7 | 48.5 | 57.0 | 56.2 | 57.0 | 54.7 | 52.2 | 59.5 | 57.8 | 54.0 |

Reading:
- **Dev select value peaked at 58.40 (iteration 50)**, vs 56.99 for rl1's best, then drifted back to about 57.
- **The test gain is smaller than the dev gain.** It is about +1.0 on test against +1.4 on dev. This is the expected optimism of picking the maximum of noisy dev evals, and why the headline numbers come from the separate test seeds.
- **The policy had stopped moving much.** KL to the reference stayed at 0.06–0.08, the per-token NLL at about 0.075, and clipfrac at ≤0.0003. Further gains likely need a change rather than more iterations at lr 1e-6 — for example a higher lr or KL schedule, a stronger opponent mix, or legal-list SFT as the starting point (see the ablation below).

## Ablation: legal-move list in the prompt
Same SFT recipe as `sft1` (same data, 1.5 epochs, lr 2e-5, same seed). The only change is a compact list of legal moves before `Move:`, grouped by source and colour:
```
Legal moves:
F1 blue: 1 2 3 4 5 floor
C red: 2 floor
...
```
This adds 80 tokens to the average prompt (281 → 361, +29%).

| Agent (raw decoding, test seeds) | illegal % | vs random | vs greedy: own vs opp / win % | vs teacher: own vs opp / win % |
|---|---|---|---|---|
| SFT final | 0.03 | 60.7 | 58.7 vs 41.7 / 81.9 | 48.9 vs 54.7 / 37.6 |
| SFT final + legal list | 0.00 | 62.3 | 59.7 vs 42.8 / 81.3 | 50.2 vs 54.6 / 40.5 |

| Paired Δ own (legal list − no list) | vs random | vs greedy | vs teacher |
|---|---|---|---|
| after epoch 1 | +1.4 [0.0, 2.9] | −0.1 [−1.3, 1.1] | +1.9 [0.8, 2.9] |
| final (1.5 epochs) | **+1.6 [0.4, 2.7]** | +1.0 [−0.1, 2.0] | **+1.3 [0.3, 2.3]** |

Reading:
- **The list helps a little.** It gives about +1 to +1.5 own points, with the CI excluding zero against random and teacher. Win rates don't change significantly (vs teacher +2.9 pts [−1.1, 6.7]).
- **It fits the teacher better.** Validation move agreement with the teacher is 0.70 vs 0.67, and validation loss 0.157 vs 0.168.
- **Legality was never the bottleneck.** Without the list the model already wrote illegal moves in only 0.03% of moves.
- **It costs compute.** Prompts are 29% longer. On a shared GPU, training throughput was 8.3k vs 12.1k tok/s and the test eval took 500 vs 300 s per matchup. Part of that gap is GPU contention, not prompt length.
- **The RL stages above use the no-list prompt.** The gain is about a third to a half of what RL added on top of SFT. So the list is worth carrying into a future SFT → RL pipeline, but it doesn't change the conclusions here.

## Round 2: headroom probes and MC-DAgger pilot (2026-12-01)
Details and the next-step plan are in `research/PLAN2.md`. All numbers are on calibration seeds 30000–30099 (200 games per cell), with rl2 on the same deals.

| | vs random | vs greedy | vs teacher | vs g05 (held out) | vs minimax2 (held out) |
|---|---|---|---|---|---|
| rl2 (final) | 66.7 | 62.3 | 52.3 | 62.9 | 47.0 |
| Monte Carlo rollout search, generic opponent model, own-points objective | | 82.0–89.5 | 54.7–56.4 | 75.5 (with the default objective) | 45.8 (with the default objective) |
| search with an exact model of the teacher (seeds 30000–30049) | | | 69.8 (rl2: 51.9) | | |
| teacher that delays the game end to round 7 | 81.5 | | | | |
| **MC-DAgger pilot: rl2 + 1 round (mcd1), paired Δ own over 400 games** | +0.5 | +2.0 [−0.1, 4.1] | −0.1 | **+3.2 [1.3, 5.0]** | +0.7 |

Reading:
- **There is large headroom, but it is in search.**
  - It comes from multi-round planning (columns, colour sets, fewer wasted tiles) and from game-end timing vs random.
  - Exact models of the deterministic opponents add more on top.
- **One round of distilling the search into the policy recovered only a small part of it.**

## Round 2, step 1: RL v3 with a per-move Monte Carlo baseline (2026-12-04/05)
Setup (research/PLAN2.md §5, step 1; user decisions: reward α = 0.25 with a small win bonus β = 0.1, general strength first):
- **Start:** rl2/best, with KL 0.01 to it. lr 2e-6, gradient clip 2.0, 256 games per iteration (32 seeds × 8), opponents greedy 45% / teacher 45% / random 10%.
- **Baseline:** for every LLM decision, V(s) = mean RL return-to-go of 8 classical rollouts from that state (g05 plays our seat; the opponent is modelled as greedy, g05 or random). The bag order is reshuffled per rollout. V is calibrated to the realised returns by a per-(round, opponent) linear fit, and A = R − fitted V (`training/rl/mc_value.py`, `--baseline mc`). It costs about 0 s of wall time: the rollouts run on CPU while the LLM plays.
- **Before launch,** an independent review fixed a single-GPU out-of-memory crash, made dev evals vs random reproducible (the random opponent is now seeded per game), and cut GPU time per iteration by 21% (faster classical agents, bit-identical moves; fused RMSNorm).
- **Hardware:** one GPU per run (GPUs 1 and 2, shared with other users, memory capped at half a card), about 240 s per iteration.

Gate: the same start, deals and settings, with only the baseline changed. Dev own score (300 games per opponent, seeds 20000–20149) is the mean over random, greedy and teacher:

| iteration | 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| A: MC baseline (rl3a_mc) | 60.9 | 61.4 | 62.3 | 63.3 | **64.1** |
| B: group baseline, as in rl2 (rl3b_group) | 60.9 | 60.7 | 61.3 | 61.9 | 61.7 |

- B was stopped after iteration 40.
- A continued to 150 iterations, reaching dev 67.9–68.5 from iteration 100 on.
- A branch at lr 4e-6 (rl3c_mc_lr4, started from A's iteration 40, on the same deals as A) was ahead only briefly and ended below A: dev 67.7 at C's iteration 100, against 68.5 at A's matching iteration 140.
- **Final model:** the uniform weight average of A's dev-best checkpoints at iterations 100, 110 and 140 (`ckpt/rl3a_mc/avg_100_110_140`). On dev it scored 68.6, against 68.5 for the best single checkpoint.

Test seeds (10000–10499, both seats, 1000 games per cell, raw decoding, T = 0). rl2 was re-evaluated with the seeded random opponent; it reproduces its earlier numbers within 0.3.

| | vs random | vs greedy | vs teacher | vs g05 (held out) | vs minimax2 (held out) |
|---|---|---|---|---|---|
| rl2: own / opp / win % | 66.6 / 0.8 / 100 | 64.4 / 38.4 / 92.0 | 52.7 / 48.4 / 59.6 | 63.6 / 40.7 / 88.4 | 47.2 / 27.6 / 86.4 |
| **rl3 (avg): own / opp / win %** | **71.4** / 0.9 / 100 | **71.5** / 39.2 / 96.2 | **61.3** / 48.1 / 79.6 | **70.2** / 42.4 / 94.0 | **54.7** / 29.7 / 92.8 |
| Δ own, paired [95% CI] | +4.9 [+3.5, +6.2] | +7.1 [+5.7, +8.4] | +8.6 [+7.5, +9.7] | +6.6 [+5.4, +7.7] | +7.5 [+6.4, +8.7] |
| Δ win (pts) | 0 | +4.2 [+2.2, +6.3] | +20.1 [+16.4, +23.7] | +5.5 [+3.1, +7.8] | +6.5 [+3.9, +9.1] |

Reading:
- **Own score rises by 5–9 points against every opponent.** The gains vs the never-trained g05 and minimax2 (+6.6, +7.5) are as large as vs the training opponents, so this is general play rather than exploiting greedy and teacher.
- **Against the teacher, rl3 now scores 61.3**, against the teacher's own 53.4 in self-play, and wins 80% of games head to head.
- **The opponents barely score more** (+0 to +2), even though the reward penalises their points less than rl2's did (α 0.25 against 0.5).
- **It took the better baseline, not a bigger step.** With the old group baseline and otherwise identical settings, RL stayed flat. Doubling the learning rate did not help.

## Round 2, step 2: game-end control vs random (2026-12-05/06)
Goal: against an opponent that cannot end the game (random), avoid completing a wall row early, so that the game runs longer and scores more. The behaviour must stay off against opponents that can end the game.

**Probes** (dev seeds 20000–20149, 300 games vs random):

| agent | own score | rounds |
|---|---|---|
| teacher | 62.2 | 5.0 |
| end-aware teacher (penalty 30 for its own full row before round R), R = 7 / 8 / 9 | 81.5 / **82.9** / 77.9 | 6.5 / 7.0 / 7.2 |
| rl3 | 72.6 | 5.0 |
| rl3, early row-completing moves masked out (constrained decoding), R = 6 / 7 / 8 / 9 | 81.3 / **83.3** / 74.7 / 67.5 | 5.9 / 6.6 / 7.1 / 7.4 |
| rl3 masked (R = 7) only while the opponent's fullest wall row has ≤ 3 tiles | 78.5 (no change vs greedy, teacher or g05) | 5.7 |

Bug fixed on the way: the probe's old end-aware agent overrode `Evaluator.value`. The optimised search orders moves through `child_values`, so the override was silently bypassed. The penalty now lives in `agents/classical.EndAwareEvaluator`, which overrides both.

**DAgger attempts** (all from rl3, dev eval, own score vs random / greedy / teacher / g05; rl3 = 72.6 / 72.7 / 60.5 / 70.1):

| labels | result |
|---|---|
| student's move, replaced by the end-aware teacher's move where it completes a row early (2 epochs) | 72.7 / 68.8 / 58.8 / 67.8: only 34% of corrections learned, and general play suffered |
| self-masked: student plays with the mask on vs random, label = its masked argmax; anchors = its own moves vs greedy/teacher (1 epoch) | 79.1 / **58.4 / 51.0 / 55.9**: delayed against every opponent |
| self-masked + **contrast anchors** (states vs greedy/teacher where its own move completes a row early, kept, ×3) → `egsm1c` | **78.3** / 71.3 / 60.7 / 70.5: conditional |

- A second DAgger round adds little. egsm1c needs only 0.17 corrections per game, and masking it gives just 80.4.
- The remaining gap to masked rl3 (83.3) is in how well it plays the longer rounds 6–7. That is left to RL: from egsm1c with RL v3 settings, random-opponent share 20% (`rl4_r20`) and 35% (`rl4_r35`).

**RL phase** (100 iterations each from egsm1c, RL v3 settings; dev own score vs random / greedy / teacher / g05):

| iteration | rl4_r20 (20% random) | rl4_r35 (35% random) |
|---|---|---|
| 0 (egsm1c) | 78.3 / 71.3 / 60.7 / 70.5 | same |
| 30 | 82.3 / 73.6 / 62.0 / 70.4 | 81.3 / 70.3 / 62.4 / 69.2 |
| 60 | 81.1 / 71.8 / 59.5 / 69.7 | **86.5** / 72.2 / 61.4 / 72.8 |
| 80 | 78.0 / 71.8 / 59.8 / 71.5 | 83.6 / 70.9 / 63.0 / 71.7 |
| 100 | 80.0 / 72.8 / 60.4 / 71.5 | 83.8 / 72.4 / 60.4 / 71.0 |

- The 20% share is not enough: vs random it drifts between 76 and 82. At 35% the score vs random holds at 83–86 from iteration 60.
- Weight averages of rl4_r35 dev-best checkpoints:
  - it60 + it100 scores 85.2 / 72.5 / 61.6 / 70.9;
  - it40 + it60 + it100 scores 81.5 / 72.2 / 62.1 / 71.6.
- **Final rl4 = `ckpt/rl4_r35/avg_60_100`.**

**Test** (seeds 10000–10499, 1000 games per opponent), rl4 vs rl3:

| opponent | rl3 own (opp, win %) | rl4 own (opp, win %) | paired own diff [95% CI] | paired opp diff | win diff (pts) |
|---|---|---|---|---|---|
| random | 71.4 (0.9, 100) | **85.8** (2.0, 100) | **+14.3 [+12.5, +16.2]** | +1.1 | 0 |
| greedy | 71.5 (39.2, 96.2) | 72.3 (40.0, 94.9) | +0.8 [−0.4, +2.0] | +0.9 | −1.3 [−3.1, +0.5] |
| teacher | 61.3 (48.1, 79.6) | 62.2 (49.3, 76.2) | +0.9 [−0.1, +1.9] | +1.3 | −3.4 [−6.6, −0.1] |
| g05 (held out) | 70.2 (42.4, 94.0) | 72.0 (44.1, 93.5) | +1.8 [+0.7, +2.8] | +1.7 | −0.4 [−2.4, +1.5] |
| minimax2 (held out) | 54.7 (29.7, 92.8) | 56.2 (31.0, 92.4) | +1.5 [+0.4, +2.6] | +1.3 | −0.4 [−2.6, +1.8] |

- Games vs random last 6.43 rounds (rl3: 5.04). Against the four opponents that can end the game, length is unchanged at 5.00–5.01 rounds, so the delay is conditional, as intended.
- The step-2 guard holds: own score shows no loss against any opponent.
- Side effect: the game-ending opponents also score about 1 point more. The margin is roughly flat, and win rate vs teacher is 3.4 points lower, with a CI that only just excludes 0.
- This fits the reward, which weights own gain 4× above the opponent's (α = 0.25). The plan's headline metric is own score, so we accept the trade.

## Round 2, step 3: MC distillation v2 (2026-12-06), gate failed
Setup (`training/sft/mc_distill.py`, `scripts/mcd_data.sh`, `scripts/mcd_train.sh`):
- **States:** rl4 played 900 seeds each vs greedy and teacher (T = 0 and T = 1), giving 99.6k decision states. Another 20.9k states vs random are kept as anchors, labelled with rl4's own move so the game-end control is preserved.
- **Candidates:** teacher top-6, plus rl4's move, plus up to 3 rl4 samples at T = 1 (5.6 per state on average).
- **Rollouts:** 64 per candidate with the same bag reshuffles for every candidate, and 256 for the leaders in close calls (top two within 2 points; 51% of states).
- **Rollout policies:** our seat is played by g05. The opponent is a generic 1-ply model (`search:depth=1,alpha=0.25`), not the real opponent.
- **Value:** own − 0.25·opp + 2·win, the RL v3 reward in points.
- rl4's own move was the MC best in 37% of states.
- **Training:** 1 epoch at lr 5e-6 from rl4. Soft = weighted NLL on softmax(value / 2) over the candidates, with p ≥ 0.05. Hard = the MC argmax.

Dev own score vs random / greedy / teacher / g05:

| model | dev own score | held-out label agreement (decode) |
|---|---|---|
| rl4 | 85.2 / 72.5 / 61.6 / 70.9 | |
| MC distill, hard labels | 86.0 / **66.5 / 49.8 / 64.7** | 0.38 (0.40 of MC-best ties) |
| MC distill, soft targets | 85.9 / **68.8 / 53.2 / 68.3** | 0.35 |
| control: rl4 + 50 more RL v3 iterations (`rl5_cont`, avg it40 + it50) | **89.2 / 74.1** / 61.7 / 71.1 | |

- **Both labelled variants lose 3–12 points against every opponent that can end the game.** They also make opponents score less (35–47 against 40–49), so the labels teach denial at the cost of the student's own play.
- **The labels are barely learnable:** held-out agreement stays at 0.35–0.40.
- **Likely reason:** the values describe what is best when g05 plays out the rest of the game for us, and g05 is far weaker than the student. Moves that suit a weak continuation are not the student's best moves.
- Soft targets lose less than hard labels, but still lose.
- **Gate failed, so no round 2.** The GPU time went to more RL instead.

## Round 2, after step 3: RL continuation and final pick (2026-12-06/07)
- `rl5_cont`: rl4 + 80 RL v3 iterations. `rl6_cont` (lr 2e-6) and `rl6b_lr1` (lr 1e-6): 60 more iterations each, starting from rl5 avg it40 + it50. Same settings as rl4_r35, new rollout seeds.
- **Dev max-selection is biased.** rl5 avg it40 + it50 looked +4.0 vs random and +1.6 vs greedy on dev, but on test it was +1.8 [−0.4, +4.0] vs random and −1.7 [−2.7, −0.6] vs g05. The cause: we take the best of about 8 eval points on the same 300 dev games per opponent.
- **New protocol step:** candidates are picked on fresh selection seeds 40000–40249 (500 games per opponent, including minimax2; `scripts/select_eval.sh`).
- **Pre-registered rule for test:** the candidate replaces rl4 only if its own score vs random rises significantly and it shows no significant own-score drop against any of the four opponents that can end the game.

Own-score difference vs rl4 [95% CI]:

| candidate | set | random | greedy | teacher | g05 | minimax2 |
|---|---|---|---|---|---|---|
| rl5 avg it40 + it50 | selection | +4.6 [+1.4, +7.8] | +0.5 | −0.7 | −0.7 | −0.5 |
| rl5 avg it40 + it50 | test | +1.8 [−0.4, +4.0] | +0.1 | −1.1 [−2.2, +0.1] | **−1.7 [−2.7, −0.6]** | +0.0 |
| rl6_cont it30 | selection | +5.1 [+2.0, +8.2] | −0.0 | −1.3 | −0.2 | +0.0 |
| rl6_cont it30 | test | +5.1 [+2.8, +7.4] | −0.3 | −0.5 | −0.4 | **−1.5 [−2.6, −0.5]** |
| **rl6b avg it50 + it60** | selection | +6.5 [+3.2, +9.9] | +0.2 | −1.5 [−3.0, +0.1] | +0.3 | −0.4 |
| **rl6b avg it50 + it60** | test | **+6.1 [+3.7, +8.4]** | +1.1 [−0.2, +2.2] | −1.0 [−2.0, +0.0] | −0.7 [−1.7, +0.4] | −0.1 [−1.1, +0.9] |

- **rl6b passes the rule and is the final model** (`ckpt/rl6b_lr1/avg_50_60`). rl6_cont fails (minimax2).
- **Test own score (win %)** for rl6b:
  - random 91.8 (100);
  - greedy 73.4 (96.5);
  - teacher 61.2 (76.3);
  - g05 71.3 (93.1);
  - minimax2 56.1 (90.0).
- **Caveat:** vs teacher, both sets point the same way (−1.0 and −1.5), so a loss of about 1 point there is probably real.
- If a strict "no loss anywhere" model is wanted, rl4 remains the alternative.
- The RL gains have plateaued apart from the score vs random. The low-lr run was the only one that kept improving vs random without drifting elsewhere.

## Reproduce

### 1. Environment setup (portable)

Create a virtual environment anywhere with `scripts/setup_venv.sh` (set `TORCH_INDEX_URL`, e.g. `https://download.pytorch.org/whl/cu124`, if your CUDA driver needs a specific PyTorch wheel index):

```shell
bash scripts/setup_venv.sh
source .venv/bin/activate
```

Or install manually into any existing Python ≥ 3.10 environment:

```shell
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch "transformers>=5.15" "flash-linear-attention>=0.4.2" \
    safetensors tokenizers huggingface_hub einops accelerate tqdm \
    "numpy>=1.24" matplotlib setuptools packaging pyyaml
python -m pip install -e ./packages/azul-env --no-deps
```

### 2. Table IV: inference ablation on the final model

Table IV is an **inference-time** ablation of the same final model (`Lyan233/Qwen3.5-0.8B-Azul`, trained without a legal-move list), varying `--legal_list` (off vs on) and decoding (`raw` vs `constrained`) on seeds `10500:10510` (10 seeds × 2 seat assignments = 20 games per row) against `teacher` at `T = 0`, prefix `none`. (By contrast, `scripts/run_ablation_legal.sh` below runs the **SFT training** ablation.)

```shell
# Download the final model weights (or: git lfs clone https://www.modelscope.cn/Lyan233/Qwen3.5-0.8B-Azul.git models/Qwen3.5-0.8B-Azul)
python -m pip install modelscope
modelscope download --model Lyan233/Qwen3.5-0.8B-Azul --local_dir models/Qwen3.5-0.8B-Azul

# Without --legal_list (raw and constrained)
python -m evaluation.eval_llm \
    --model models/Qwen3.5-0.8B-Azul --name rl6b \
    --modes raw,constrained --prefix none --opponents teacher \
    --seeds 10500:10510 --temperature 0 --out eval_out/table4/no_list

# With --legal_list (raw and constrained)
python -m evaluation.eval_llm \
    --model models/Qwen3.5-0.8B-Azul --name rl6b \
    --modes raw,constrained --prefix none --opponents teacher \
    --seeds 10500:10510 --temperature 0 --legal_list --out eval_out/table4/legal_list

# Generate the 4-row Table IV directly from the two-seat game records (games_*_teacher.jsonl)
python -m evaluation.table4 \
    --no_list eval_out/table4/no_list \
    --legal_list eval_out/table4/legal_list \
    --opponent teacher
```

Or run the evaluation + table generation together:

```shell
bash scripts/reproduce_table4.sh models/Qwen3.5-0.8B-Azul eval_out/table4
```

### 3. Full training & evaluation pipeline

```shell
python -m unittest discover -s tests -t .                        # sim/env + text tests
python -m evaluation.arena --a "random;greedy;minimax2;teacher" --b "random;greedy;teacher" --seeds 10000:10500
python -m evaluation.eval_llm --model base_model --name base --prefix none --seeds 10000:10500 --out <dir>
python -m training.sft.gen_data --games 6000 --seed0 1000000 --out train.jsonl.gz      # + val: 200 games, seed0 1900000
python -m training.sft.train_sft --model base_model --train train.jsonl.gz --val val.jsonl.gz --out ckpt/sft1 \
    --epochs 1.5 --lr 2e-5 --grad_ckpt --save_epochs
bash scripts/pipeline_after_sft.sh                               # DAgger -> evals -> RL (rl1)
bash scripts/stage_rl2.sh <rl1 pid> "YYYY-mm-dd HH:MM"           # rl2 continuation + test eval of its best
bash scripts/run_ablation_legal.sh <gpu>                         # legal-move-list SFT training ablation
python -m evaluation.compare --a <eval dir A> --b <eval dir B> --mode raw   # paired deltas
python -m evaluation.plots --summaries <eval dirs>/summary.jsonl --rl_logs ckpt/rl1/log.jsonl ckpt/rl2/log.jsonl \
    --rl_round2 "rl3=ckpt/rl3a_mc/log.jsonl" "rl4=ckpt/rl4_r35/log.jsonl" "rl5=ckpt/rl5_cont/log.jsonl:50" \
                "rl6b=ckpt/rl6b_lr1/log.jsonl" --out research/figures
```
