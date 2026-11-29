#!/usr/bin/env bash
# Evaluate a checkpoint on the test seeds: raw + constrained decoding vs random, greedy, teacher.
# usage: scripts/eval_ckpt.sh <ckpt_dir> <name> <gpu> [seeds] [extra eval_llm flags, e.g. --legal_list]
set -euo pipefail
CKPT=$1; NAME=$2; GPU=$3; SEEDS=${4:-10000:10500}; EXTRA=${5:-}
cd ~/code/azul-llm
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. .venv/bin/python -m evaluation.eval_llm --model "$CKPT" --name "$NAME" \
  --modes raw,constrained --prefix none --opponents "random;greedy;teacher" --seeds "$SEEDS" --workers 10 $EXTRA \
  --out ~/data/azul-llm/eval/$NAME
