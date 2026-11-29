#!/usr/bin/env bash
# Prompt-format ablation: identical to sft1 (same data, schedule and seed) except --legal_list.
# The test-set evals of epoch 1 and of the final checkpoint pair with sft1_ep1 and sft1.
# usage: scripts/run_ablation_legal.sh <gpu>
set -uo pipefail
GPU=${1:-1}
cd ~/code/azul-llm
D=~/data/azul-llm
PY=".venv/bin/python"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for the legal-list token cache"
until grep -q "train.jsonl.gz 333016" $D/logs/tok_legal.log 2>/dev/null; do sleep 20; done

log "SFT with legal-move list (GPU $GPU)"
CUDA_VISIBLE_DEVICES=$GPU $PY -m training.sft.train_sft --model base_model --train $D/sft/train.jsonl.gz \
  --val $D/sft/val.jsonl.gz --out $D/ckpt/sft_legal --epochs 1.5 --lr 2e-5 --batch_seqs 128 --micro_tokens 16384 \
  --grad_ckpt --eval_every 400 --n_decode 1000 --save_epochs --legal_list > $D/logs/sft_legal.log 2>&1 &
TRAIN=$!
while [ ! -f $D/ckpt/sft_legal/epoch1/tokenizer_config.json ] && kill -0 $TRAIN 2>/dev/null; do sleep 30; done
sleep 20
if [ -f $D/ckpt/sft_legal/epoch1/tokenizer_config.json ]; then
  log "epoch-1 eval (same GPU, training continues)"
  bash scripts/eval_ckpt.sh $D/ckpt/sft_legal/epoch1 sft_legal_ep1 $GPU 10000:10500 --legal_list \
    > $D/logs/eval_sft_legal_ep1.log 2>&1
fi
wait $TRAIN
log "training exited ($?)"
if [ ! -f $D/ckpt/sft_legal/tokenizer_config.json ]; then log "no final checkpoint"; exit 1; fi
log "final eval"
bash scripts/eval_ckpt.sh $D/ckpt/sft_legal sft_legal $GPU 10000:10500 --legal_list > $D/logs/eval_sft_legal.log 2>&1
log "ablation done"
