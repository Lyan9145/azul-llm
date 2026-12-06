#!/usr/bin/env bash
# MC distillation v2 data for one round: collect (GPU) -> student samples (GPU) -> MC labels (CPU).
# usage: scripts/mcd_data.sh <round> <student ckpt> <gpu> <seed0> [games]
cd ~/code/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$3
K=$1; M=$2; S=$4; G=${5:-greedy:900,teacher:900,random:300}
D=~/data/azul-llm/sft/mcd$K; mkdir -p $D
echo "[$(date '+%F %T')] collect mcd$K from $M"
.venv/bin/python -m training.sft.mc_distill collect --model $M --out $D --games $G --seed0 $S || exit 1
echo "[$(date '+%F %T')] sample"
.venv/bin/python -m training.sft.mc_distill sample --model $M --records $D --seed $S || exit 1
echo "[$(date '+%F %T')] label"
.venv/bin/python -m training.sft.mc_distill label --records $D --workers 80 || exit 1
echo "[$(date '+%F %T')] data mcd$K done"
