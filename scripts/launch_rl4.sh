#!/usr/bin/env bash
# Step 2 RL phase (research/PLAN2.md): RL v3 settings from egsm1c (game-end-control SFT), with a larger
# share of random-opponent games so the longer games vs random get trained. GPU 1: random 20%; GPU 2: 35%.
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model $D/ckpt/egsm1c --iters 100 --seed0 3300000 --seeds_per_iter 32 --group 8
  --alpha 0.25 --beta 0.1 --lr 2e-6 --grad_clip 2.0 --kl 0.01
  --minibatches 4 --micro_tokens 4096 --mem_frac 0.5 --old_lp sampler --workers 16 --sampler_device cuda:0
  --eval_every 10 --eval_seeds 20000:20150 --save_every 10
  --baseline mc --v_n 8 --v_me g05 --v_workers 16 --v_calib round_opp"
CUDA_VISIBLE_DEVICES=1 setsid nohup .venv/bin/python -m training.rl.train_rl $COMMON --out $D/ckpt/rl4_r20 \
  --opponents greedy:0.4,teacher:0.4,random:0.2 > $D/logs/rl4_r20.log 2>&1 < /dev/null &
echo "rl4_r20 pid $!"
CUDA_VISIBLE_DEVICES=2 setsid nohup .venv/bin/python -m training.rl.train_rl $COMMON --out $D/ckpt/rl4_r35 \
  --opponents greedy:0.325,teacher:0.325,random:0.35 > $D/logs/rl4_r35.log 2>&1 < /dev/null &
echo "rl4_r35 pid $!"
