#!/usr/bin/env bash
# After rl1: test-eval rl1/best, continue RL as rl2 from rl1/last (same reference policy) until STOP_AT,
# then test-eval rl2/best if its dev selection value beats rl1's best.
# usage: scripts/stage_rl2.sh <rl1_pid> "<YYYY-mm-dd HH:MM stop time>"
set -uo pipefail
RL1_PID=$1; STOP_AT=$2
cd ~/code/azul-llm
D=~/data/azul-llm
PY=".venv/bin/python"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*"; }
best_value() {  # best dev select_value among saved-best evals (iter > 0) in a log.jsonl
  $PY -c "import json,sys; v=[json.loads(l)['select_value'] for l in open(sys.argv[1]) if '\"new_best\": true' in l]; print(max(v) if v else -1)" "$1"
}

log "waiting for rl1 (pid $RL1_PID)"
while kill -0 $RL1_PID 2>/dev/null; do sleep 30; done
RL1=$D/ckpt/rl1/best; [ -f $RL1/tokenizer_config.json ] || RL1=$D/ckpt/rl1/last
log "rl1 done; test eval of $RL1 (dev best $(best_value $D/ckpt/rl1/log.jsonl))"
bash scripts/eval_split.sh $RL1 rl1 0 2 > $D/logs/eval_rl1.log 2>&1
log "rl2 from rl1/last until $STOP_AT"
CUDA_VISIBLE_DEVICES=0,2 $PY -m training.rl.train_rl --model $D/ckpt/rl1/last --ref $D/ckpt/dagger1 --out $D/ckpt/rl2 \
  --iters 200 --stop_at "$STOP_AT" --seed0 3100000 --seeds_per_iter 16 --group 8 \
  --opponents greedy:0.45,teacher:0.45,random:0.1 --alpha 0.5 --beta 0.25 --lr 1e-6 --kl 0.01 --minibatches 4 \
  --eval_every 10 --eval_seeds 20000:20100 --save_every 10 --async_rollouts --sampler_device cuda:1 --workers 14 \
  > $D/logs/rl2.log 2>&1
V1=$(best_value $D/ckpt/rl1/log.jsonl); V2=$(best_value $D/ckpt/rl2/log.jsonl)
log "rl2 done; dev best rl1 $V1, rl2 $V2"
if [ -f $D/ckpt/rl2/best/tokenizer_config.json ] && $PY -c "import sys; sys.exit(0 if float('$V2') > float('$V1') else 1)"; then
  log "test eval of rl2/best"
  bash scripts/eval_split.sh $D/ckpt/rl2/best rl2 0 2 > $D/logs/eval_rl2.log 2>&1
fi
log "stage done"
