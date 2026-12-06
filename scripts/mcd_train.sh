#!/usr/bin/env bash
# Train on an MC distillation mix and dev-eval the result.
# usage: scripts/mcd_train.sh <name> <init ckpt> <gpu> <target soft|hard> <tau> "<labels files>" [epochs=1] [lr=5e-6]
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; M=$2; GPU=$3; TGT=$4; TAU=$5; L=$6; EP=${7:-1}; LR=${8:-5e-6}
D=~/data/azul-llm; X=$D/sft/mix_$N
echo "[$(date '+%F %T')] mix $N ($TGT, tau $TAU) from $L"
.venv/bin/python -m training.sft.mc_distill mix --labels $L --out $X --target $TGT --tau $TAU || exit 1
W=""; [ "$TGT" = soft ] && W=--use_weights
echo "[$(date '+%F %T')] SFT $N from $M"
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m training.sft.train_sft --model $M --train ${X}_train.jsonl.gz \
  --val ${X}_val.jsonl.gz --out $D/ckpt/$N --epochs $EP --lr $LR --warmup 50 --batch_seqs 128 --micro_tokens 8192 \
  --grad_ckpt --mem_frac 0.5 --eval_every 400 $W 2>&1 | grep -vE "Warning|warn|python version|Loading weights|causal_conv" || exit 1
echo "[$(date '+%F %T')] dev eval $N"
bash scripts/dev_eval_pick.sh $GPU $N=$D/ckpt/$N
echo "[$(date '+%F %T')] $N done"
