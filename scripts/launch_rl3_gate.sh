#!/usr/bin/env bash
# RL v3 gate (research/PLAN2.md section 5, step 1): A = per-move MC baseline (GPU 1), B = group baseline (GPU 2).
# Same start, seeds and config otherwise. Each run is single-GPU and capped at half the card (shared machine).
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--model $D/ckpt/rl2/best --iters 150 --seed0 3200000 --seeds_per_iter 32 --group 8
  --opponents greedy:0.45,teacher:0.45,random:0.1 --alpha 0.25 --beta 0.1 --lr 2e-6 --grad_clip 2.0 --kl 0.01
  --minibatches 4 --micro_tokens 4096 --mem_frac 0.5 --old_lp sampler --workers 16 --sampler_device cuda:0
  --eval_every 10 --eval_seeds 20000:20150 --save_every 10"
CUDA_VISIBLE_DEVICES=1 setsid nohup .venv/bin/python -m training.rl.train_rl $COMMON --out $D/ckpt/rl3a_mc \
  --baseline mc --v_n 8 --v_me g05 --v_workers 16 --v_calib round_opp > $D/logs/rl3a_mc.log 2>&1 < /dev/null &
echo "rl3a_mc pid $!"
CUDA_VISIBLE_DEVICES=2 setsid nohup .venv/bin/python -m training.rl.train_rl $COMMON --out $D/ckpt/rl3b_group \
  --baseline group --v_n 0 > $D/logs/rl3b_group.log 2>&1 < /dev/null &
echo "rl3b_group pid $!"
