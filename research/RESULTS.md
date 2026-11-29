# Azul post-training: results log

Work in progress. Every number comes from `evaluation/` on ps. The protocol is in `research/PLAN.md` §10:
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
- **It writes legal moves essentially always.** Constrained decoding adds nothing, so the remaining gap to the teacher (53.4 vs teacher) is decision quality, not format.

## Reproduce
```shell
bash scripts/setup_ps_venv.sh                                   # venv on ps
python -m unittest discover -s tests -t .                        # sim/env + text tests
python -m evaluation.arena --a "random;greedy;minimax2;teacher" --b "random;greedy;teacher" --seeds 10000:10500
python -m evaluation.eval_llm --model base_model --name base --prefix none --seeds 10000:10500 --out <dir>
python -m training.sft.gen_data --games 6000 --seed0 1000000 --out train.jsonl.gz      # + val: 200 games, seed0 1900000
python -m training.sft.train_sft --model base_model --train train.jsonl.gz --val val.jsonl.gz --out ckpt/sft1 \
    --epochs 1.5 --lr 2e-5 --grad_ckpt --save_epochs
bash scripts/pipeline_after_sft.sh                               # DAgger -> evals -> RL
```
