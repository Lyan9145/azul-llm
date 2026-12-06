#!/usr/bin/env bash
# RL v3 continuation (settings of rl4_r35 / rl5_cont) from any checkpoint on new rollout seeds.
# usage: scripts/launch_rl_cont.sh <gpu> <init ckpt> <out name> <seed0> [iters=60] [lr=2e-6]
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$1 setsid nohup .venv/bin/python -m training.rl.train_rl \
  --model $2 --iters ${5:-60} --seed0 $4 --seeds_per_iter 32 --group 8 \
  --alpha 0.25 --beta 0.1 --lr ${6:-2e-6} --grad_clip 2.0 --kl 0.01 \
  --minibatches 4 --micro_tokens 4096 --mem_frac 0.5 --old_lp sampler --workers 16 --sampler_device cuda:0 \
  --eval_every 10 --eval_seeds 20000:20150 --save_every 10 \
  --baseline mc --v_n 8 --v_me g05 --v_workers 16 --v_calib round_opp \
  --opponents greedy:0.325,teacher:0.325,random:0.35 --out $D/ckpt/$3 > $D/logs/$3.log 2>&1 < /dev/null &
echo "$3 pid $!"
