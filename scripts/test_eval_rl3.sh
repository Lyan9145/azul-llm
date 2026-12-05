#!/usr/bin/env bash
# Test-seed eval (raw) incl. held-out g05 and minimax2. usage: scripts/test_eval_rl3.sh <gpu> <name> <ckpt> [wait_pid]
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU=$1; N=$2; C=$3; W=${4:-}
[ -n "$W" ] && while kill -0 $W 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m evaluation.eval_llm --model $C --name $N --modes raw --prefix none \
  --opponents "random;greedy;teacher;g05;minimax2" --seeds 10000:10500 --workers 16 --max_batch 512 --out ~/data/azul-llm/eval/test3_$N
