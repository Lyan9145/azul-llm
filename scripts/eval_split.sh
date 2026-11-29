#!/usr/bin/env bash
# Fast test-set eval (raw decoding only) split over two GPUs: vs teacher on one, vs random+greedy on the other.
# usage: scripts/eval_split.sh <ckpt_dir> <name> <gpu_a> <gpu_b> [seeds] [extra eval_llm flags]
set -uo pipefail
CKPT=$1; NAME=$2; GA=$3; GB=$4; SEEDS=${5:-10000:10500}; EXTRA=${6:-}
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=~/data/azul-llm/eval/$NAME
run() { CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -m evaluation.eval_llm --model "$CKPT" --name "$NAME" --modes raw \
  --prefix none --opponents "$2" --seeds "$SEEDS" --workers 10 $EXTRA --out $OUT; }
run $GA "teacher" &
A=$!
run $GB "random;greedy"
wait $A
