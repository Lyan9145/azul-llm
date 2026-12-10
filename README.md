# Azul LLM

Post-training **Qwen3.5-0.8B-Base** to play two-player [Azul](https://en.wikipedia.org/wiki/Azul_(board_game)) (standard coloured wall, 5 factories) with supervised fine-tuning, DAgger and reinforcement learning. The demonstration player, the LLM and all evaluation opponents move and score through the same environment.

## Final result

The final model is `rl6b` (`ckpt/rl6b_lr1/avg_50_60`, the weight average of RL checkpoints 50 and 60). The pipeline was SFT, then DAgger, then RL v3 with a Monte Carlo baseline, then game-end control, then RL continuation.

**Model weights:** [Lyan233/Qwen3.5-0.8B-Azul](https://modelscope.cn/models/Lyan233/Qwen3.5-0.8B-Azul) on ModelScope (bf16, Apache-2.0). The model card gives the prompt format and a usage example.

Own score per game on held-out **test seeds 10000–10499**. Each seed is played twice with seats swapped, so every cell is 1000 games. Decoding is raw (free generation, T = 0, no legal-move masking).

| Model | vs random | vs greedy | vs teacher (win %) | vs g05 (held out) | vs minimax2 (held out) |
|---|---|---|---|---|---|
| Base model, zero-shot | 2.8 | 1.0 | 0.7 (0%) | | |
| Base model, decoding masked to legal moves | 14.7 | 9.2 | 6.3 (0.2%) | | |
| SFT (teacher distillation) | 60.7 | 58.7 | 48.9 (37.6%) | | |
| SFT + DAgger + RL (round 1, `rl2`) | 66.5 | 64.3 | 52.4 (60.1%) | 63.6 | 47.2 |
| + RL v3 with a per-move MC baseline (`rl3`) | 71.4 | 71.5 | 61.3 (79.6%) | 70.2 | 54.7 |
| + game-end control vs random (`rl4`) | 85.8 | 72.3 | 62.2 (76.2%) | 72.0 | 56.2 |
| **+ RL continuation at lr 1e-6 (`rl6b`, final)** | **91.8** | **73.4** | **61.2 (76.3%)** | **71.3** | **56.1** |
| Teacher (depth-3 search) | 63.0 | 60.9 | 53.4 (50%) | | |

Win rate of the final model: 100% vs random, 96.5% vs greedy, 76.3% vs teacher, 93.1% vs g05 and 90.0% vs minimax2.

The main findings:
- **The base model cannot play.** It writes an illegal move 90–100% of the time. Even when its output is forced to be legal, it scores only 8–15 points.
- **SFT does most of the work.** Distilling a depth-3 search teacher gives +58 points vs greedy. After SFT the model writes illegal moves in only 0.03% of decisions.
- **RL takes the student past its teacher.** The final model outscores the teacher against every common opponent. Head-to-head it scores 61.2 points and wins 76% of games. The teacher scores 53.4 against itself.
- **The gains generalise.** The opponents g05 and minimax2 were never used in training. Against them, round 2 added +7.7 and +8.9 own points over `rl2`, about as much as against the training opponents.
- **A better RL baseline mattered more than a larger step.** Using the mean of classical rollouts from each state as the baseline gave +5–9 points against all opponents. The old group-mean baseline stayed flat with the same settings, and doubling the learning rate did not help.
- **Game-end control is conditional.** Against random, which never ends the game, the model learned not to complete a wall row early. Games against random now last 6.4 rounds instead of 5.0. That was worth +14.3 points in `rl4`, and +20.4 over `rl3` by the final model. Games against opponents that can end the game still last 5.0 rounds, and own score there did not drop.
- **Caveats:**
  - Compared with `rl4`, `rl6b` is +6.1 [+3.7, +8.4] vs random and flat elsewhere. It is probably about 1 point worse vs the teacher (−1.0 [−2.0, +0.0]). If a strict "no loss anywhere" model is needed, `rl4` is the alternative.
  - MC-label distillation (round 2, step 3) failed its gate and is not part of the final model.

![score panels](research/figures/score_panels.png)
![RL dev curves](research/figures/rl_curves.png)

The full results log is [research/RESULTS.md](research/RESULTS.md). It has every intermediate model, paired differences with 95% bootstrap CIs, the training curves, the legal-move-list ablation and the failed experiments. The plans are [research/PLAN.md](research/PLAN.md) (round 1) and [research/PLAN2.md](research/PLAN2.md) (round 2).

## Evaluation protocol

- **Seeds:**
  - test seeds 10000–10499, used for headline numbers only;
  - dev seeds 20000–20149, used during training;
  - fresh selection seeds 40000–40249, used to pick between final candidates without dev max-selection bias;
  - calibration seeds 30000–30099.
- **Seats:** every seed is played with both seat assignments.
- **Statistics:** 95% bootstrap CIs resample seeds. Model comparisons use paired differences on the same deals (`evaluation/compare.py`).
- **Headline metric:** own score, because the project prioritised points. Win rate and opponent score are reported too.
- **Opponents:** `random`, `greedy` (1-ply), `teacher` (depth-3 paranoid in-round search) and the held-out `g05` and `minimax2`. All are in `agents/classical.py`.

## Method summary

1. **Interface.** The model reads a perspective-normalised text board of 257–319 tokens and writes one move string such as `F3 yellow 2`. There is no chain-of-thought and no legal-move list.
2. **SFT.** 333k teacher positions from 6000 games, trained for 1.5 epochs at lr 2e-5.
3. **DAgger.** One round of teacher labels on positions the student visited.
4. **RL** (`training/rl/train_rl.py`):
   - PPO-clip on a length-normalised sequence ratio, with KL to a reference policy;
   - only fixed opponents, never live self-play, so the own-score term cannot be inflated by collusion;
   - the round-2 reward is `[Δown − 0.25·Δopp]/20` plus a small win bonus, paid as round-level reward-to-go;
   - the round-2 baseline is the mean return of 8 classical rollouts from each decision state (`training/rl/mc_value.py`), computed on CPU while the GPU plays.
5. **Game-end control.** A self-masked DAgger round with contrast anchors (`training/sft/endgame_dagger.py`), then RL with a 35% share of random opponents.
6. **Engineering:**
   - a fast pure-Python simulator, cross-checked move by move against the environment;
   - lockstep batched games;
   - a flash-linear-attention conv patch;
   - the LM head computed only at move positions;
   - left-padding correctness checked in fp32.

## Repository layout

- `packages/azul-env/` holds the rules, the observable state, legal actions and game results. Its `examples/` and `tests/` validate the environment. It is adapted from MIT-licensed code; see `LICENSE.upstream`.
- `agents/` holds the classical agents (`classical.py`), the fast simulator (`sim.py`) and the LLM adapter with raw and constrained decoding (`llm.py`).
- `training/sft/` covers SFT data generation, SFT training, DAgger, end-game DAgger and MC distillation.
- `training/rl/` covers RL training and the MC value baseline.
- `evaluation/` covers the arena, the LLM evaluation, paired comparison, plots and replay export.
- `research/` holds the plans, the results log, the figures and the headroom probes.
- `scripts/` holds launchers for each stage, plus checkpoint averaging and selection evals.
- `visualizer/` is an offline HTML board for stepping through games. Open `visualizer/index.html`. Generate replays with `python visualizer/export_replays.py --seed 42`. To replay a given game, pass its deal seed with `--seed` and the moves with `--actions`.

## Quick start

```shell
python -m pip install -e ./packages/azul-env
python packages/azul-env/examples/random_game.py                 # one random-vs-random game
python -m unittest discover -s tests -t .                        # simulator/env + text tests
python -m evaluation.arena --a "random;greedy;minimax2;teacher" --b "random;greedy;teacher" --seeds 10000:10500
```

The training and evaluation commands for each stage are in the "Reproduce" section of [research/RESULTS.md](research/RESULTS.md). The model weights are not in this repository; download them from [ModelScope](https://modelscope.cn/models/Lyan233/Qwen3.5-0.8B-Azul). Training and LLM evaluation need a CUDA GPU, `transformers>=5.15` and `flash-linear-attention>=0.4.2` (see `scripts/setup_venv.sh`).

### Reproducing Table IV (inference ablation)

Table IV evaluates the **same** final checkpoint (`Lyan233/Qwen3.5-0.8B-Azul`, trained without a legal-move list) at inference time across all four combinations of `--legal_list` (off / on) and decoding (`raw` / `constrained`) on seeds `10500:10510` (both seats per seed, 20 games per row) against `teacher` at `T = 0`, prefix `none`. (This is an inference-time ablation, distinct from `scripts/run_ablation_legal.sh`, which retrains SFT with `--legal_list`.)

```shell
# 1. Generic environment setup (works from any clone path; or install manually with pip)
bash scripts/setup_venv.sh
source .venv/bin/activate

# 2. Download the final model weights from ModelScope
pip install modelscope
modelscope download --model Lyan233/Qwen3.5-0.8B-Azul --local_dir models/Qwen3.5-0.8B-Azul

# 3. Run the 2x2 inference ablation (without / with --legal_list; raw & constrained)
python -m evaluation.eval_llm \
    --model models/Qwen3.5-0.8B-Azul --name rl6b \
    --modes raw,constrained --prefix none --opponents teacher \
    --seeds 10500:10510 --temperature 0 --out eval_out/table4/no_list

python -m evaluation.eval_llm \
    --model models/Qwen3.5-0.8B-Azul --name rl6b \
    --modes raw,constrained --prefix none --opponents teacher \
    --seeds 10500:10510 --temperature 0 --legal_list --out eval_out/table4/legal_list

# 4. Aggregate the two-seat game records into the 4-row Table IV
python -m evaluation.table4 \
    --no_list eval_out/table4/no_list \
    --legal_list eval_out/table4/legal_list \
    --opponent teacher
```

Steps 3–4 can also be run in one command via `bash scripts/reproduce_table4.sh models/Qwen3.5-0.8B-Azul eval_out/table4`.
