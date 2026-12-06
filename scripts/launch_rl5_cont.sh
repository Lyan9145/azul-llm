#!/usr/bin/env bash
# Step 3 control (research/PLAN2.md): plain RL v3 continued from rl4 (rl4_r35 avg it60+it100) on new
# rollout seeds, same settings as rl4_r35. MC distillation must beat this to be worth its cost.
# usage: scripts/launch_rl5_cont.sh <gpu> [iters=80]
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=$1 setsid nohup .venv/bin/python -m training.rl.train_rl \
  --model $D/ckpt/rl4_r35/avg_60_100 --iters ${2:-80} --seed0 3500000 --seeds_per_iter 32 --group 8 \
  --alpha 0.25 --beta 0.1 --lr 2e-6 --grad_clip 2.0 --kl 0.01 \
  --minibatches 4 --micro_tokens 4096 --mem_frac 0.5 --old_lp sampler --workers 16 --sampler_device cuda:0 \
  --eval_every 10 --eval_seeds 20000:20150 --save_every 10 \
  --baseline mc --v_n 8 --v_me g05 --v_workers 16 --v_calib round_opp \
  --opponents greedy:0.325,teacher:0.325,random:0.35 --out $D/ckpt/rl5_cont > $D/logs/rl5_cont.log 2>&1 < /dev/null &
echo "rl5_cont pid $!"
