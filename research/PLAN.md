# Post-training Qwen3.5-0.8B-Base to play two-player Azul: research notes and plan

Status: research and plan only, nothing trained yet. Written 2026-11-29.
Numbers marked *measured* come from `research/calibrate_baselines.py`, run on ps.

---

## 0. Summary

- **Pipeline:** teacher distillation (SFT), then DAgger, then outcome-based RL. Each stage is evaluated with the same protocol: fixed seeds, swapped seats, fixed opponents.
- **Baseline:** the base model, prompted zero-shot and few-shot, is evaluated with that same protocol. Its result is the floor that every trained checkpoint must beat with a statistically significant margin.
- **Classical agents bracket the score range.** A random legal player scores about **3** points. A 1-ply greedy player scores about **55** against random and about **52** against itself. A 2-ply minimax (the teacher) beats greedy **71%** of the time (*measured*). So the improvement we need to show is large and easy to measure. Base ≈ random is the floor, and greedy and minimax are the bars to clear.
- **Model interface:** the model reads a compact text board from the mover's perspective and writes one short move string (`F3 yellow 2`), with no chain-of-thought. Legality is learned and measured. A constrained decoder that only allows legal moves is an optional safety net, and its results are reported separately.
- **RL reward:**
  - It is **zero-sum**: score difference plus a win bonus.
  - It is **split by round** and paid as reward-to-go, which is unbiased and has lower variance.
  - The baseline is the mean over a group of games that share one deal seed. The seed fixes the factory deals for rounds 1–5 (*measured*: 250 of 250 rounds identical), so this mean removes deal luck exactly.
  - Legality is a gate on the reward, not a shaping term.
  - There are no heuristic style rewards.
- **Infrastructure:** a small custom training loop (HF transformers plus flash-linear-attention) on GPUs 0 and 2. TRL and verl are not used, for the reasons in §12.

---

## 1. Starting point

### 1.1 Environment (`packages/azul-env`)
- Two players, standard colored wall, 5 factories. There are 180 fixed action IDs: `30·source + 6·color + target`, where source 0 is the center and sources 1–5 are F0–F4. About 84 actions are legal on the opening move.
- The env is deterministic given the seed. The bag is shuffled once, so **the factory deals for rounds 1–5 depend only on the seed, not on how anyone plays**. The bag only refills from the discard in round 6 or later.
- Reasonable players finish in about 5 rounds and **about 52 moves** (≈26 per player). Random players take about 70 moves.
- `text.py` is empty, so nothing renders the state for an LLM yet.
- The env has no public `clone()`. The calibration script clones `GameState` internals. A real `clone(reshuffle_hidden=True)` should be added (§5).

### 1.2 Model (`~/code/azul-llm/base_model` on ps)
- The checkpoint is `Qwen3_5ForConditionalGeneration`: a VLM checkpoint with a vision tower and an MTP head. The text part is 24 layers in the pattern 3 × Gated DeltaNet (linear attention) + 1 × gated full attention. Hidden size is 1024, vocab is 248k with tied embeddings, and the file is 1.7 GB in bf16.
- It needs transformers 5.x. Use ≥ 5.15, which has the GDN tree-packing support that TRL requires (TRL issue #8406), plus `flash-linear-attention` for fast kernels.
- **Known pitfalls with this architecture:**
  - **Sequence packing:** it leaks GDN state across samples (OpenRLHF #1421).
  - **Left padding:** it can contaminate the conv/recurrent state, so batched outputs differ from single-sequence outputs (Unsloth #9708, MaxText #5295).
  - **vLLM:** it loads the VLM class and can hit weight-prefix mismatches (vLLM #36275).
  - These are all silent: wrong log-probs, no error. §12 lists the correctness gates for them.

### 1.3 Machine (ps)
- 4 × RTX 4090 48 GB, all shared. We use **GPUs 0 and 2**, as the user said. At the time of checking, 19.5 GB was already used on GPU 0 and 24.7 GB on GPU 2. GPU 2 also drives the display.
- **The disk is 99% full, with 49 GB free.** This is the tightest constraint. Budget in §12.
- The CPU is saturated: load is about 231 on 224 cores. Env and teacher work must stay lean.
- `zys` has no Python ML stack. A project venv is needed at `~/code/azul-llm/.venv`.

### 1.4 Classical baselines (*measured*, 100 seeds × 2 seat orders = 200 games each)

| Matchup (A vs B) | Score A | Score B | Diff | A win % (ties ½) | Moves | s/game |
|---|---|---|---|---|---|---|
| random vs random | 3.0 | 3.0 | +0.0 | 50.0 ± 6.7 | 70 | 0.01 |
| greedy vs random | 55.4 | 1.1 | +54.4 | 100.0 | 53 | 0.11 |
| greedy vs greedy | 52.4 | 52.4 | 0.0 | 50.0 ± 6.8 | 52 | 0.19 |
| minimax2 vs random | 54.5 | 0.5 | +54.0 | 100.0 | 52 | 0.96 |
| minimax2 vs greedy | 45.0 | 34.7 | +10.4 | 71.2 ± 6.2 | 51 | 1.00 |

How the agents work:
- **greedy:** 1-ply. It maximizes a "heuristic-0" projected score difference, plus a small credit for partly filled pattern lines.
- **Heuristic-0:** settle the full pattern lines, apply the floor penalty, add the end-game bonuses.
- **minimax2:** 2-ply. It takes the top 12 of its own moves and checks each against the opponent's best reply, scored with the same evaluation.

**Takeaway for reward design:** minimax2 wins more often but scores fewer points of its own (45, against greedy's 52 in greedy vs greedy), because it spends moves denying the opponent. Maximizing your own score and maximizing your chance to win are different objectives in Azul. §9 handles this explicitly.

---

## 2. What the literature says, and what we take from it

| Line of work | Key result | What we take |
|---|---|---|
| **Distillation / SFT from an engine**: searchless chess (Ruoss et al. 2024), DeepMind MAV (Schultz et al., ICML 2025), LLMs on complex card games (arXiv 2509.01328), Xiangqi-R1 (2507.12215) | Supervised training on engine or expert decisions gives strong, legal play. Xiangqi-R1 goes legality SFT → strategy SFT → GRPO. Card-game SFT gets LLMs close to strong game AIs. | Start with SFT on teacher moves. It is the most reliable way to get a big, clear jump over the base model. |
| **DAgger** (Ross et al. 2011); **on-policy distillation** (Agarwal et al. ICLR 2024; Thinking Machines blog 2025) | Pure behavior cloning compounds errors on states the student visits but the expert never did. Labeling the student's own states with the teacher fixes this cheaply. | Our teacher is a cheap program that can label any state, so DAgger fits well. |
| **GRPO family**: GRPO (DeepSeekMath), DAPO (clip-higher, dynamic sampling, token loss), Dr. GRPO (no std/length normalization bias), GSPO (sequence-level ratio), CISPO | These differ in how they normalize over long texts and how they clip. | Our action is a ~5-token string, so the length and token-normalization differences mostly disappear. What matters is **advantage estimation and reward design**. We use a sequence-level ratio, clip-higher, batch-level normalization rather than per-group std, and a small KL. |
| **Game self-play RL for LLMs**: SPIRAL (2506.24119) | Self-play on zero-sum games works, but only with **role-conditioned baselines** (RAE). Without them, training collapses. | Baselines are conditioned on seat and round. Self-play reward must be zero-sum. |
| **Multi-turn credit assignment**: GiGPO (step groups via repeated anchor states), VinePPO (Monte Carlo values from resets), RAGEN/StarPO (trajectory-level, prone to collapse) | Step-level credit beats trajectory-level. A simulator you can reset gives unbiased per-state values without a critic. | Two tricks specific to our env: (a) **same-seed game groups**, where deals are identical, give an exact luck-free baseline; (b) **branch rollouts from saved states**, VinePPO-style, are an optional upgrade. |
| **Legal-action policies**: TWOSOME (2401.14151) | Normalizing the LLM's probabilities over valid actions makes RL always-legal and sample-efficient. | A constrained decoder over a trie of legal move strings is our optional safety net and the setup for the RL-from-base ablation. |
| **Azul AI**: Rzepecki 2025 thesis (superhuman alpha-beta + NNUE, #1 on BGA); Xebia blog; Azul_AI repo (PPO < greedy) | Random-rollout MCTS plays very badly because floor penalties punish random play. Alpha-beta with a good evaluation is strong. Their heuristic-0 is "settle lines + bonuses, return the score difference". A from-scratch PPO agent was **weaker than greedy**. | The teacher is search plus heuristic-0, now and later. Don't rely on RL from scratch, so do SFT first. Greedy is a real bar, not a strawman. |
| **Tic-tac-toe GRPO on 0.5–1.5B models** (2610.39182); chess post-training (2507.00726) | Warm-starting from a legal-move checkpoint consistently helps. A sparse best-move reward gives a weak signal, and a dense reward from a value network helps. Representations depend on the input format. | Keep **one fixed board format** across all stages, and use dense but unbiased returns (§9). |

There is no prior work that fine-tunes an LLM to play Azul. Board Game Bench only evaluates off-the-shelf LLMs on it.

---

## 3. Pipeline overview

```
               ┌───────────── classical agents (CPU) ─────────────┐
               │ random · greedy · minimax2 (teacher v1) · [v2]   │
               └───────┬───────────────────────────┬──────────────┘
                       │ label states              │ opponents
 base model ─► S1 baseline eval ─► S2 SFT ─► S3 DAgger ×2–3 ─► S4 RL (outcome, zero-sum)
                       │              │            │                  │
                       └──────────────┴── same arena eval (fixed seeds, seat-swap, CIs) ──┘
```

---

## 4. Model interface

**Prompt:** plain text, from the mover's perspective, at most ~400 tokens. The same format is used for every stage, including the base-model baseline. The baseline also gets a rules preamble and few-shot examples.

```
Azul 2p. Round 2. You to move.
Factories:
F1: blue blue red white
F2: -
F3: yellow yellow yellow black
F4: red red black white
F5: blue yellow black black
Center: red white white +first-player-token
You: score 7, floor 0
 line1 (cap 1): red 1
 line2 (cap 2): -
 line3 (cap 3): blue 2
 line4 (cap 4): -
 line5 (cap 5): black 3
 wall: B . . . . | . B . . . | . . . . . | . . . . . | . . . . K
Opponent: score 9, floor 1
 ...
Move:
```

Design rules:
- The prompt says You/Opponent rather than seat numbers, so one policy works from either seat.
- Color names are the same everywhere.
- Capacities and counts are explicit.
- The wall is a fixed 5×5 grid showing the letters of filled cells. Adjacency scoring depends on position.
- The final wording is fixed after measuring token counts with the real tokenizer. Qwen splits digits into single tokens.

**Output:** a canonical move string `<source> <color> <line>`, followed by a newline. Source is `C` or `F1`–`F5`, color is one of the five names, and line is `1`–`5` or `floor`. Examples: `F3 yellow 2`, `C red floor`. `parse_move()` maps the string to an `action_id` deterministically.
- This is better than the raw ID (`137`). The ID is an arbitrary arithmetic code, while the move string reuses tokens that appear in the prompt.
- **No chain-of-thought.** At 0.8B, CoT would multiply inference cost, make credit assignment harder, and has no supervision source. A short structured rationale is possible later work, not part of this plan.
- **No legal-move list in the prompt by default.** The model has to learn the rules, and we measure how well. Ablation A4 adds the list.

**Two decoding modes:**
- **raw:** free generation. An illegal or unparsable move is counted, and the arena then plays a random legal move.
- **constrained:** a logits mask over a trie of the currently legal move strings.

Headline numbers use **raw**. Constrained results are reported alongside.

---

## 5. Classical agents (`agents/`)

| Agent | Role | Strength (*measured*) | Cost |
|---|---|---|---|
| `random` | floor, sanity check | 3 points | ~0 |
| `greedy` | main evaluation bar, opponent | 55 vs random, 50% vs itself | ~4 ms/move |
| `minimax2` | **teacher v1**, strong opponent | 71% vs greedy | ~40 ms/move on the loaded CPU |
| `alphabeta_round` (optional v2) | stronger teacher and evaluation ceiling | target: >65% vs minimax2 | to be measured |

- **v2 design:** alpha-beta to the end of the current round. Within a round Azul is deterministic perfect information, so this search is exact up to the evaluation. It adds move ordering and evaluation features from Rzepecki's heuristic-11: top-row progress, column and color-set potential, first-player token value, wasted tiles. We build it only if the SFT/DAgger student reaches teacher v1 and RL needs a higher target.
- **Hidden information:** any search that goes past the end of a round must **reshuffle the unseen bag** in its clones, so the teacher can't peek at future deals. This is the `clone(reshuffle_hidden=True)` helper to add to the env package.

---

## 6. Stage S1: base-model baseline (the "before" number)

- **Prompt variants:** zero-shot (rules preamble + board + `Move:`) and 3-shot (adds three board→teacher-move examples).
- **Decoding:** each variant in both raw and constrained modes.
- **Evaluation:** arena games against random and greedy (§10).
- **Expected:**
  - raw: high illegal rate, play close to random;
  - constrained: close to random.
- This **separates two things**: knowing the rules (legality) and playing well (score and win rate given legal moves).

---

## 7. Stage S2: SFT, distilling the teacher

**Data:**
- Each seat's behaviour policy is sampled per game from: teacher 50%, greedy 25%, teacher with ε = 0.2 random moves 25%. The first 0–4 moves are random, to widen state coverage (DART-style noise).
- **Every** decision state, for both seats, is labeled with the teacher's move. Teacher ties are broken canonically, by lowest ID.
- We also store the teacher's top-5 scored moves, for soft labels and for regret metrics.
- About 5k games ≈ **260k positions**, roughly 1.5–3 CPU-hours on 16 workers.
- Seeds are split: train ≥ 1,000,000; dev 20000–20199; test 10000–10499.

**Training:**
- Full fine-tune of the language weights. The vision tower and MTP head are frozen and kept out of the optimizer, but saved, so the checkpoint stays a valid `Qwen3_5ForConditionalGeneration`.
- bf16 weights with fp32 Adam state. AdamW, learning rate 1e-5, 3% warmup, cosine down to 1e-6. Effective batch 256 sequences, 2 epochs (~2k steps). Gradient checkpointing, maximum sequence length 512.
- Loss is cross-entropy **on the move tokens and the newline only**. Hidden states are sliced to those ~6 positions before the LM head, because full 248k-vocab logits over 512 tokens would cost GBs.

**Checks:** raw legality on held-out positions, top-1 agreement with the teacher, teacher-regret, then arena games.

**Variant:** soft targets, i.e. cross-entropy against a softmax over the teacher's top-k move scores. Try this only if hard labels plateau.

---

## 8. Stage S3: DAgger (on-policy distillation)

2–3 iterations. In each one:
1. Play ~1000 games: the current model (sampling at T = 1, plus argmax) against a mix of opponents.
2. Label every state the student visited with the teacher.
3. Add these to the dataset, capped and weighted toward recent iterations.
4. Fine-tune for 1 epoch from the current checkpoint at learning rate 5e-6.

This fixes compounding errors at the cost of CPU time only. Expect the student to come close to teacher strength (~70% vs greedy).

---

## 9. Stage S4: RL from game outcomes (reward design)

### 9.1 Principles
1. **Reward the real objective.** Only shape in ways that provably don't change the optimal policy: an exact decomposition of the true return, and baselines.
2. **Zero-sum reward is mandatory in self-play.** If a shared policy is rewarded for its own score in both seats, it learns to cooperate and inflate both scores instead of playing Azul.
3. **Legality is a gate, not a large penalty.**
4. **Keep magnitudes bounded and variance low** by grouping on the seed.
5. **No hand-made style rewards**, such as "+1 for completing a line" or "+x for top rows". They make the policy myopic, can be gamed, and cap play at heuristic strength. Heuristics belong in the teacher or the critic, not in the reward.

### 9.2 The return
Let `D_k` be (my score − opponent's score) right after the round-`k` scoring, with `D_0 = 0`. Then `Δ_k = D_k − D_{k−1}`, which includes the end-game bonuses when `k = K`, the last round. Let `w ∈ {+1, 0, −1}` be the result: win, draw or shared win, or loss.

For a move made during round `k`:

```
G = (1/σ) · Σ_{j=k..K} γ^{j−k} · Δ_j  +  β · γ^{K−k} · w          σ = 20, β = 0.5, γ = 1 (default)
```

- With γ = 1 this is the **reward-to-go of the final outcome**: `(d_final − D_{k−1})/σ + β·w`. A move can't affect points banked in earlier rounds, so dropping them is **unbiased** and **reduces variance** compared with crediting every move with the full final score.
- **Score difference instead of win/loss alone:**
  - win/loss is very sparse;
  - against a weak opponent every game in a group is a win, so all advantages are zero (the "all-correct group" problem DAPO tackles with dynamic sampling).
  - The score difference keeps the signal alive.
  - The bonus β·w keeps the objective aligned with winning.
- `γ < 1` (ablation A1: 0.8) trades a little bias toward near-term points for lower variance.
- **Own-score knob:** `G' = G + λ·(own reward-to-go)/σ`, allowed **only against fixed opponents**, never in self-play. Default λ = 0. Ablation λ = 0.5 measures the points-versus-wins trade-off from §1.4. See open decision §15.1.

### 9.3 Legality gate
If an output is unparsable or illegal:
- the arena plays a random legal move so the game continues;
- that sample gets a fixed advantage `A_illegal = −1` in normalized units, replacing its outcome-based advantage;
- the illegal rate is logged.

After SFT the illegal rate should be under 1%, so this mostly guards against drift. The KL term in §9.5 also helps here. A large penalty such as −10 would dominate the variance and push the policy toward "safe" floor dumps.

### 9.4 Advantage, i.e. credit assignment
- **Default: seed-group baseline.** Each rollout group is G = 8 games that share (deal seed, opponent, LLM seat). Within a group, the deals for rounds 1–5 are identical (*measured*), so returns differ **only through decisions**.
  - `A = G − mean_group(G at the same round k and seat)`, a role-and-round-conditioned baseline in the spirit of SPIRAL's RAE plus GRPO.
  - Then divide by a running batch-level std, not a per-group std (Dr. GRPO).
- **Upgrade 1: state critic.** `b(s_t) = V_ψ(features(s_t))` is a small MLP on a ~150-dim numeric encoding of the board, trained by mean-squared error on `G`. It can be initialized from heuristic-0 features. It is a baseline only, so it adds no bias. Switch to it when its explained variance beats the group baseline. Group baselines weaken after round 1 as the boards diverge.
- **Upgrade 2: branch rollouts (VinePPO/GiGPO-style).** For a random 10–20% of states:
  1. fork K = 4 resampled moves;
  2. play each fork to the end of the game with the same policy and opponent;
  3. set `A = G(a_i) − mean_j G(a_j)`.

  This is an exact per-state GRPO group. It is cheap here because the env can be replayed, and its variance is low because the deals are fixed by the seed. Use it if the default signal is too noisy (stalled dev win rate, low advantage SNR).

### 9.5 Optimizer and loss
- PPO-clip surrogate on the **sequence log-prob of the move string**. The move is one decision, so the ratio is sequence-level as in GSPO, which for ~5 tokens is effectively the same as token-level.
- Clip ε_low = 0.2 and ε_high = 0.28 (clip-higher). Two passes over each rollout batch in minibatches.
- `β_KL = 0.01` toward the SFT/DAgger reference (k3 estimator), for legality and to limit drift.
- AdamW at learning rate 1e-6, gradient clip 1.0.
- Log action-level entropy, computed exactly by enumerating legal moves on a fixed probe set of 512 states.

### 9.6 Opponents and curriculum
- Per group, the opponent is sampled from: greedy 30%, minimax2 30%, **self-play** with the current policy 20% (both seats train, zero-sum), and frozen past snapshots 20% (a fictitious-play pool against cycling).
- Groups are balanced across seats, since seat 0 moves first.
- As the win rate against greedy goes above ~80%, shift weight toward minimax2 and snapshots.

### 9.7 Batch sizes and stopping
- About 32 seeds × 8 games = 256 games per iteration, about 6.7k LLM decisions.
- Evaluate on the 200-game dev set every 10 iterations.
- Keep the best checkpoint by dev win rate against minimax2.
- Run the 1000-game test set **once** on the final selected checkpoints.

---

## 10. Evaluation protocol (`evaluation/arena.py`)

- **Test seeds:** 10000–10499, 500 deals × 2 seat orders = **1000 games per matchup**. These seeds are never used in training. Dev seeds are 20000–20199.
- **Opponents:** random, greedy, minimax2, plus head-to-head between LLM checkpoints. The key one is post-trained vs base.
- **Decoding:** argmax for the main numbers, T = 1 secondary. Both raw and constrained modes, as in §4.
- **Metrics:**
  - mean own score, mean opponent score, mean difference, win % (ties ½);
  - illegal rate per move and per game;
  - average moves, latency per move;
  - on positions: top-1 agreement with the teacher, mean teacher-regret.
- **Statistics:** bootstrap 95% CIs paired by seed. A gain counts as an "improvement" only if the paired-bootstrap CI of the difference excludes 0.
- **Logging:** every game logs env version, seed, and the ordered action IDs. Any game can be replayed in `visualizer/` with `export_replays.py --seed … --actions …`.

**Results table to fill in.** Classical rows are already *measured*, at 200 games each. They will be re-run at 1000 games on the test seeds.

| Agent | legal % (raw) | vs Random: score / win% | vs Greedy: score / win% | vs Minimax2: score / win% |
|---|---|---|---|---|
| Random | 100 | 3.0 / 50 | 1.1 / 0 | 0.5 / 0 |
| Greedy | 100 | 55.4 / 100 | 52.4 / 50 | 34.7 / 28.8 |
| Minimax2 (teacher) | 100 | 54.5 / 100 | 45.0 / 71.2 | n/a |
| Base, 0-shot (raw / constrained) | ? | ? | ? | ? |
| Base, 3-shot (raw / constrained) | ? | ? | ? | ? |
| SFT | ? | ? | ? | ? |
| SFT + DAgger | ? | ? | ? | ? |
| SFT + DAgger + RL | ? | ? | ? | ? |

**Success criteria:**
- **SFT:** raw legal rate ≥ 99%; ≥ 50% win against greedy; own score much higher than the base model, with a CI that excludes the base result. This is the headline "post-training raised the score" result.
- **DAgger:** ≥ 65% against greedy.
- **RL:** ≥ 50% against minimax2 (surpassing the teacher), and a significant improvement over DAgger on win % against both greedy and minimax2.

---

## 11. Ablations, by priority

| # | Question | Arms |
|---|---|---|
| A1 | Reward design | zero-sum diff + win (default) · win/loss only · own score only (fixed opponents) · γ = 0.8 · λ = 0.5 own-score mix |
| A2 | Credit assignment | seed-group baseline · + state critic · + branch rollouts |
| A3 | Is SFT needed? | RL from the base model with constrained decoding (TWOSOME-style), same budget |
| A4 | Interface | legal-move list in the prompt · constrained vs raw decoding |
| A5 | Opponents | fixed greedy · pool (default) · pure self-play |

---

## 12. Infrastructure and budget

**Why a custom loop and not TRL or verl:**
- Each sample is one decision of ~5 tokens inside a multi-turn game with heuristic opponents and custom advantages. That is awkward in single-turn GRPO trainers.
- The model is small, so a ~600-line loop is simpler.
- It avoids the known GDN packing and padding issues in TRL and OpenRLHF.
- No sequence packing anywhere.

**Stack:** venv at `~/code/azul-llm/.venv` with:
- torch 2.10 (CUDA wheel matching driver 595 / CUDA 13.2)
- transformers ≥ 5.15
- flash-linear-attention ≥ 0.4.2
- causal-conv1d (optional)
- numpy

vLLM is left out at first. It saves ~4 GB of disk and avoids its VLM weight-name issue. Revisit it only if inference becomes the bottleneck.

**GPUs:**
- GPU 0, ~29 GB free: the learner. A full fine-tune needs ≈ 1.5 GB weights + 9 GB fp32 master copy and Adam state + 1.5 GB gradients + activations with checkpointing, so about 15–18 GB.
- GPU 2, ~24 GB free, also drives the display: rollout and evaluation inference plus reference-model log-probs, under 6 GB.
- Weights sync once per iteration through `/dev/shm`.

**Rough throughput** (to be measured on the real hardware):

| Workload | Size | Estimated time |
|---|---|---|
| SFT, one epoch | 260k positions × ~450 tokens ≈ 120M tokens | ~2–4 h |
| RL, one iteration | ~3M prefill tokens for rollouts + training | ~5–8 min, so about 150–200 iterations/day |

**Disk:** ~49 GB free. Planned use stays under ~30 GB:

| Item | Size |
|---|---|
| venv | ~8 GB |
| checkpoints (at most 5 × 1.7 GB, weights only) | ~9 GB |
| one resumable optimizer state, overwritten | ~9 GB |
| data (jsonl.gz) | ≤ 3 GB |

Check `df` before every write.

**CPU:** use 8–16 workers. Teacher labels are generated offline. Env stepping is cheap: 0.01 s per random game.

**Correctness gates.** All four must pass before any training:
1. Render → parse round trip for every legal action over 10k random states.
2. **Padding invariance.** Move-token log-probs must match within 1e-3 between a single unpadded sequence, a right-padded batch, and the left-padded batch used for generation. If left padding fails, use right-padded prefill or group prompts by length.
3. Save/load round trip: identical logits, and the checkpoint still loads as `Qwen3_5ForConditionalGeneration`.
4. Env replay determinism (already covered by tests).

**Code layout:**

| Path | Contents |
|---|---|
| `packages/azul-env/src/azul_env/text.py` | `render_prompt`, `format_move`, `parse_move` |
| env package | `clone()` helper |
| `agents/` | `random`, `greedy`, `minimax2`, `llm_agent` (HF + constrained decoding) |
| `evaluation/arena.py` | evaluation arena |
| `training/sft/` | `gen_data.py`, `train_sft.py`, `dagger.py` |
| `training/rl/` | `rollout.py`, `rewards.py`, `train_rl.py` |
| `research/` | this plan, the calibration script |

---

## 13. Milestones and go/no-go

| Milestone | Deliverable | Go criterion | Est. |
|---|---|---|---|
| M0 | venv, `text.py`, agents, arena, correctness gates | gates pass; arena reproduces the §1.4 table | 1 day |
| M1 | base-model baseline rows | numbers with CIs | 0.5 day |
| M2 | SFT checkpoint | legal ≥ 99%, ≥ 50% vs greedy, base→SFT gain significant | 1–1.5 days |
| M3 | DAgger ×2–3 | ≥ 65% vs greedy | 1 day |
| M4 | RL | ≥ 50% vs minimax2, significant over M3 | 2–4 days |
| M5 | ablations A1–A2 (+A3 if time), report | — | 2–3 days |

If M2 misses its criterion, change the data (coverage, size) or the interface (A4) before touching RL. If M4 stalls, apply upgrade 1, then upgrade 2 (§9.4), then teacher v2 (§5).

---

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Qwen3.5 / GDN software is immature (silent log-prob errors) | pin versions; §12 gates; no packing; fall back to the torch GDN path |
| Shared GPUs fill up or slow down | small footprint, checkpoint/resume, `CUDA_VISIBLE_DEVICES=0,2` only |
| Disk full | strict checkpoint retention; ask before deleting anything (e.g. the 7.5 GB pip cache) |
| CPU saturation slows the teacher | offline labeling; few workers; cheap opponents during RL |
| RL entropy collapse or drift | KL to reference, clip-higher, entropy and illegal-rate monitoring, early stopping on the dev set |
| Exploiting one opponent's weaknesses | opponent pool, evaluation against several opponents, head-to-head ladder |
| Capped at teacher strength | RL stage; teacher v2; branch-rollout advantages |

---

## 15. Open decisions for the user

1. **Headline "score" metric.** Own points, or win rate and score difference? Recommendation: win % and difference as the primary metrics, with own score always reported. The RL default is zero-sum (λ = 0). λ > 0 is possible against fixed opponents if own points are the priority.
2. **Legal-move list in the prompt.** Default: no, the model learns the rules. Ablation A4 tests it.
3. **Disk.** Is it OK to create the ~8 GB venv on ps? Should the 7.5 GB `~/.cache/pip` be cleared?

---

## 16. References

**Game-playing LLMs**
- SPIRAL: https://arxiv.org/abs/2506.24119
- Xiangqi-R1: https://arxiv.org/abs/2507.12215
- Tic-tac-toe GRPO analysis: https://arxiv.org/abs/2610.39182
- Chess post-training: https://arxiv.org/abs/2507.00726
- MAV (DeepMind): https://arxiv.org/abs/2412.12119
- LLMs on complex card games: https://arxiv.org/abs/2509.01328
- Searchless chess: https://arxiv.org/abs/2402.04494

**Distillation**
- DAgger: https://arxiv.org/abs/1011.0686
- On-policy distillation: https://thinkingmachines.ai/blog/on-policy-distillation/

**RL algorithms and credit assignment**
- GRPO (DeepSeekMath): https://arxiv.org/abs/2402.03300
- DAPO: https://arxiv.org/abs/2503.14476
- Dr. GRPO: https://arxiv.org/abs/2503.20783
- GSPO: https://arxiv.org/abs/2507.18071
- Survey of GRPO variants: https://arxiv.org/abs/2611.10844
- GiGPO: https://arxiv.org/abs/2505.10978
- VinePPO: https://arxiv.org/abs/2410.01679
- TWOSOME: https://arxiv.org/abs/2401.14151

**Azul AI**
- Rzepecki 2025 thesis: https://jakubkowalski.tech/Supervising/Rzepecki2025ImplementingSuperhuman.pdf
- Xebia blog: https://xebia.com/blog/writing-board-game-ai-bots-the-good-the-bad-and-the-ugly/
- Azul_AI (PPO < greedy): https://github.com/feather1232421/Azul_AI

**Qwen3.5 tooling**
- Model card: https://huggingface.co/Qwen/Qwen3.5-0.8B-Base
- ms-swift guide: https://swift.readthedocs.io/en/latest/BestPractices/Qwen3_5-Best-Practice.html
- TRL #8406: https://github.com/huggingface/trl/issues/8406
- OpenRLHF #1421: https://github.com/OpenRLHF/OpenRLHF/issues/1421
- vLLM #36275: https://github.com/vllm-project/vllm/issues/36275
- Unsloth #9708: https://github.com/unslothai/unsloth/issues/9708
- MaxText #5295: https://github.com/AI-Hypercomputer/maxtext/pull/5295
