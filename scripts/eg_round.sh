#!/usr/bin/env bash
# One game-end-control DAgger round after collection: build the mix from all rounds so far, SFT from the
# given model, dev-eval. usage: scripts/eg_round.sh <round> <init_ckpt> <gpu> "<record files...>" [epochs=1]
set -uo pipefail
K=$1; INIT=$2; GPU=$3; FILES=$4; EPOCHS=${5:-1}
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p $D/sft/eg${K}
log "mix round $K from: $FILES"
$PY scripts/eg_mix.py --out $D/sft/eg${K}/mix --dup ${DUP:-3} --keep ${KEEP:-20000} --anchor ${ANCHOR:-20000} --contrast_dup ${CDUP:-1} $FILES || exit 1
log "SFT eg${K} from $INIT"
CUDA_VISIBLE_DEVICES=$GPU $PY -m training.sft.train_sft --model $INIT --train $D/sft/eg${K}/mix_train.jsonl.gz \
  --val $D/sft/eg${K}/mix_val.jsonl.gz --out $D/ckpt/eg${K} --epochs $EPOCHS --lr 5e-6 --warmup 50 --batch_seqs 128 \
  --micro_tokens 8192 --grad_ckpt --eval_every 200 --n_decode 500 --mem_frac 0.5 > $D/logs/eg${K}_train.log 2>&1 || exit 1
log "dev eval eg${K}"
bash scripts/dev_eval_pick.sh $GPU eg${K}=$D/ckpt/eg${K} > $D/logs/dev_eg${K}.log 2>&1
grep "\[raw" $D/logs/dev_eg${K}.log
log "round $K done"
