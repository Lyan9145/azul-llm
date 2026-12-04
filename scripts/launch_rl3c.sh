#!/usr/bin/env bash
# RL v3 branch C: from rl3a_mc best_it0040 with lr 4e-6 (A continues at 2e-6). seed0 = A's seed at iteration 41,
# so C's rollouts use the same deals as A's from then on; same KL anchor (rl2/best).
cd ~/code/azul-llm
D=~/data/azul-llm
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=2 setsid nohup .venv/bin/python -m training.rl.train_rl \
  --model $D/ckpt/rl3a_mc/best_it0040 --ref $D/ckpt/rl2/best --out $D/ckpt/rl3c_mc_lr4 \
  --iters 110 --seed0 3201280 --seeds_per_iter 32 --group 8 \
  --opponents greedy:0.45,teacher:0.45,random:0.1 --alpha 0.25 --beta 0.1 --lr 4e-6 --grad_clip 2.0 --kl 0.01 \
  --minibatches 4 --micro_tokens 4096 --mem_frac 0.5 --old_lp sampler --workers 16 --sampler_device cuda:0 \
  --eval_every 10 --eval_seeds 20000:20150 --save_every 10 \
  --baseline mc --v_n 8 --v_me g05 --v_workers 16 --v_calib round_opp > $D/logs/rl3c_mc_lr4.log 2>&1 < /dev/null &
echo "rl3c pid $!"
