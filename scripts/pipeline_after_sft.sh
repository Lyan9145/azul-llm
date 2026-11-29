#!/usr/bin/env bash
# Chain the post-SFT stages so the GPUs never sit idle:
#   A (GPU 2): when sft1/epoch1 is saved -> DAgger data from the epoch-1 student
#   B: when sft1 is final -> GPU 0: DAgger training | GPU 2: test-set eval of SFT
#   C: when DAgger training is done -> GPU 2: test-set eval of DAgger; then RL (trainer GPU 0, sampler GPU 2)
set -uo pipefail
cd ~/code/azul-llm
D=~/data/azul-llm
PY=".venv/bin/python"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_for() { while [ ! -f "$1" ]; do sleep 30; done; sleep 20; }
log() { echo "[$(date '+%F %T')] $*"; }

log "A: waiting for epoch-1 checkpoint"
wait_for $D/ckpt/sft1/epoch1/tokenizer_config.json
log "A: DAgger collection with sft1/epoch1"
CUDA_VISIBLE_DEVICES=2 $PY -m training.sft.dagger --model $D/ckpt/sft1/epoch1 --games 1200 --seed0 2000000 \
  --workers 12 --out $D/sft/dagger1.jsonl.gz > $D/logs/dagger1_collect.log 2>&1
log "A: done ($(tail -1 $D/logs/dagger1_collect.log))"

log "B: waiting for final SFT checkpoint"
wait_for $D/ckpt/sft1/tokenizer_config.json
log "B: DAgger training (GPU 0) + SFT eval (GPU 2)"
CUDA_VISIBLE_DEVICES=0 $PY -m training.sft.train_sft --model $D/ckpt/sft1 \
  --train $D/sft/dagger1.jsonl.gz "$D/sft/train.jsonl.gz:120000" --val $D/sft/val.jsonl.gz \
  --out $D/ckpt/dagger1 --epochs 1 --lr 1e-5 --warmup 50 --batch_seqs 128 --micro_tokens 16384 --grad_ckpt \
  --eval_every 400 --n_decode 1000 > $D/logs/dagger1_train.log 2>&1 &
TRAIN_PID=$!
bash scripts/eval_ckpt.sh $D/ckpt/sft1 sft1 2 > $D/logs/eval_sft1.log 2>&1
log "B: SFT eval done"
wait $TRAIN_PID
log "B: DAgger training done"

log "C: RL from dagger1 (trainer GPU 0, sampler GPU 2) + DAgger eval (GPU 2)"
bash scripts/eval_ckpt.sh $D/ckpt/dagger1 dagger1 2 > $D/logs/eval_dagger1.log 2>&1 &
CUDA_VISIBLE_DEVICES=0,2 $PY -m training.rl.train_rl --model $D/ckpt/dagger1 --out $D/ckpt/rl1 --iters 150 \
  --seeds_per_iter 16 --group 8 --opponents greedy:0.45,teacher:0.45,random:0.1 --alpha 0.5 --beta 0.25 \
  --lr 1e-6 --kl 0.01 --minibatches 4 --eval_every 10 --eval_seeds 20000:20100 --save_every 10 \
  --async_rollouts --sampler_device cuda:1 --workers 14 > $D/logs/rl1.log 2>&1
log "C: RL done"
wait
log "pipeline finished"
