# Azul LLM

小组用监督微调（SFT）和强化学习（RL）训练 Qwen 玩双人 Azul。第一版采用标准彩墙和 5 个工厂。示范玩家、Qwen 和评测对手通过同一个环境落子、计分。

## 从哪里开始

用浏览器打开本地棋桌，即可逐手查看当前对局、自动播放或跳到指定轮次。页面和棋谱位于同一目录，可离线使用。[打开双人棋桌](visualizer/index.html)

负责策略或训练的同学可以在环境包的 README 中查看公开局面、合法动作编号和终局结果的格式。[azul-env 接入说明](packages/azul-env/README.md)

## 小组分工

- `packages/azul-env/` 负责规则、玩家可见的局面、合法动作和对局结果，包内的 `examples/` 和 `tests/` 用来验收环境。
- `agents/` 放玩家策略与模型适配器。玩家接收当前局面和候选动作，选出一个动作编号。
- `training/sft/` 把示范玩家的逐手记录整理成训练样本，负责 Qwen 的监督微调。
- `training/rl/` 驱动策略与环境对局，按玩家归属计算训练奖励并更新模型。
- `evaluation/` 使用固定种子和对手，交换双方座位，统计胜平负及非法输出。
- `data/` 存放示范轨迹和评测记录。
- `visualizer/` 展示环境产生的逐手快照。安装环境包后，在本目录运行 `python visualizer/export_replays.py --seed 42` 可生成随机对局。复盘已有对局时，用 `--seed` 传入发牌种子，在 `--actions` 后按顺序传入双方实际执行的动作编号。导出后刷新棋桌即可查看。

首次整局联调可运行双随机玩家示例。它打印轮数、手数和双方最终比分，再用发牌种子和动作记录回放核对终局。[可运行示例](packages/azul-env/examples/random_game.py)
