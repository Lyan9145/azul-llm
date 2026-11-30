# Azul post-training: results log

## Summary
Qwen3.5-0.8B-Base, post-trained by SFT → DAgger → RL. The table gives own score per game on test seeds (1000 games per cell, raw decoding).

| | vs random | vs greedy | vs teacher (win %) |
|---|---|---|---|
| base model | 2.8 | 1.0 | 0.7 (0%) |
| base model, legal-move masking | 14.7 | 9.2 | 6.3 (0.2%) |
| SFT (teacher distillation) | 60.7 | 58.7 | 48.9 (37.6%) |
| **SFT + DAgger + RL (final, rl2)** | **66.5** | **64.3** | **52.4 (60.1%)** |
| teacher (depth-3 search) | 63.0 | 60.9 | 53.4 (50%) |

The final model outscores the teacher it was distilled from against random and greedy. Head-to-head it beats the teacher in 60% of games, 52.4 to 48.3. RL accounts for +5.5 / +5.5 / +3.5 own points over DAgger, with every paired CI excluding 0.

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

## Reproduce
```shell
bash scripts/setup_ps_venv.sh                                   # venv on ps
python -m unittest discover -s tests -t .                        # sim/env + text tests
python -m evaluation.arena --a "random;greedy;minimax2;teacher" --b "random;greedy;teacher" --seeds 10000:10500
python -m evaluation.eval_llm --model base_model --name base --prefix none --seeds 10000:10500 --out <dir>
python -m training.sft.gen_data --games 6000 --seed0 1000000 --out train.jsonl.gz      # + val: 200 games, seed0 1900000
python -m training.sft.train_sft --model base_model --train train.jsonl.gz --val val.jsonl.gz --out ckpt/sft1 \
    --epochs 1.5 --lr 2e-5 --grad_ckpt --save_epochs
bash scripts/pipeline_after_sft.sh                               # DAgger -> evals -> RL (rl1)
bash scripts/stage_rl2.sh <rl1 pid> "YYYY-mm-dd HH:MM"           # rl2 continuation + test eval of its best
bash scripts/run_ablation_legal.sh <gpu>                         # legal-move-list SFT ablation
python -m evaluation.compare --a <eval dir A> --b <eval dir B> --mode raw   # paired deltas
python -m evaluation.plots --summaries <eval dirs>/summary.jsonl --rl_logs ckpt/rl1/log.jsonl ckpt/rl2/log.jsonl \
    --out research/figures
```
