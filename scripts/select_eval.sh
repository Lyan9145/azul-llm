#!/usr/bin/env bash
# Fresh-seed selection eval (seeds never used for picking): 500 games per opponent incl. minimax2.
# Use it to choose among candidates whose dev numbers were maxima over many eval points (selection bias).
# usage: scripts/select_eval.sh <gpu> <name>=<ckpt> ...
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU=$1; shift
for nc in "$@"; do
  N=${nc%%=*}; C=${nc#*=}
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m evaluation.eval_llm --model $C --name $N --modes raw --prefix none \
    --opponents "random;greedy;teacher;g05;minimax2" --seeds 40000:40250 --workers 16 --max_batch 512 \
    --out ~/data/azul-llm/eval/sel_$N
done
echo SELDONE
