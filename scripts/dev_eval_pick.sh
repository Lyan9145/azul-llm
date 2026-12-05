#!/usr/bin/env bash
# Dev-seed eval (same seeds as RL selection) of candidate checkpoints, for picking the test candidate.
# usage: scripts/dev_eval_pick.sh <gpu> <name>=<ckpt> ...
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU=$1; shift
for nc in "$@"; do
  N=${nc%%=*}; C=${nc#*=}
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m evaluation.eval_llm --model $C --name $N --modes raw --prefix none \
    --opponents "random;greedy;teacher;g05" --seeds 20000:20150 --workers 16 --max_batch 512 --out ~/data/azul-llm/eval/dev_$N
done
