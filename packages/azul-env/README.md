# azul-env

双人 Azul 的游戏环境，使用固定彩墙和 5 个工厂。座位编号为 `0` 和 `1`。一次决策由当前玩家选一个工厂或中央区，拿走其中某种颜色的全部砖，再选一条图案线或地板放置。环境负责判断合法性、推进轮次和计分。

版本 `0.1.0` 提供完整双人对局。`game/` 实现棋盘规则和动作表，`env.py` 提供开局与走子接口，`observation.py` 生成可逐手保存的公开局面。

## 组员如何接入

在 `azul-llm/` 根目录，用 Python 3.10 或更高版本执行 `python -m pip install -e ./packages/azul-env`。安装名是 `azul-env`，Python 包名是 `azul_env`。

```python
from azul_env import AzulEnv

env = AzulEnv()
opening = env.reset(seed=36)
action_id = opening["legal_action_ids"][0]
turn = env.step(action_id)
assert turn["current_player"] == 1
```

一个实例管理一局棋。`reset()` 开新局，可传入发牌种子，第一轮由座位 0 先手。之后每次调用 `step(action_id)`，只执行当前玩家的一手。轮末铺墙、地板扣分、下一轮补砖或终局结算都由这次调用自动完成。下一手看返回的座位，因为拿到先手标记的人可能连续走上一轮最后一手和下一轮第一手。若整轮无人从中央取砖，本包约定由上一轮先手继续开局。

`reset` 和成功的 `step` 都返回以下字段，使用普通整数、列表和字典即可读取。

- `current_player` 是下一位要行动的座位，终局为 `None`。
- `observation` 是公开局面。`round_number` 从 1 起算。`factories` 依次列出 F0～F4，和中央区 `center` 一样，每处都用 `blue/yellow/red/black/white` 五个键记录数量，空位记 0。`first_player_marker` 的值为 `"center"` 或持有者的座位编号。
- `observation["boards"]` 按座位排列。`pattern_lines` 的每行含 `color` 和 `count`，空行为 `None` 和 0。`wall` 为 5×5 网格，已铺格标颜色、空格为 `None`。`floor` 按放置顺序列出砖，先手标记写作 `"starting_player"`。`score` 是当前分数。每次返回独立快照，可直接序列化为 JSON。
- `legal_action_ids` 是本手合法编号的升序列表。RL 端可把这些编号对应的位置标为真，得到长度 180 的布尔掩码。
- `terminated` 表示对局是否结束。`result` 在进行中为 `None`。若有玩家铺满墙面的一条横行，本轮结算并加上终局奖励分后游戏结束。此时合法候选为空，`result["scores"]` 按座位 0、1 给出最终分数，`result["winners"]` 列出胜者座位。若同分，先比较完整横行数，仍相同则两人共享胜利，记为 `[0, 1]`。

`step` 接收整数。输入字符串、浮点数或布尔值会抛出 `TypeError`，越界或本手非法的编号会抛出 `ValueError`。原玩家可在同一局面重选。首次开局前或终局后调用 `step` 会抛出 `RuntimeError`，调用 `reset` 即可开始新局。

## 动作编号

双人局有 6 个来源、5 种颜色、6 个目标，对应固定编号 `0`～`179`。三个序号都从 0 起算，顺序沿用参考项目的动作表。

- 来源依次为中央区、F0、F1、F2、F3、F4。
- 颜色依次为蓝、黄、红、黑、白。
- 目标依次为第 1～5 条图案线、地板。棋盘上写的“第 2 行”对应目标序号 1。

动作编号等于 `30 × 来源序号 + 6 × 颜色序号 + 目标序号`。候选列表随局面变化，每个编号的含义固定。

## 运行随机对局和测试

在小组仓库里可直接双击浏览器棋桌，查看当前导出的对局。观看时可用左右方向键前后移动，用空格播放或暂停。[打开离线棋桌](../../visualizer/index.html)

在已安装环境包的 `azul-llm/` 根目录执行以下命令。

```shell
python packages/azul-env/examples/random_game.py
python -m unittest discover -s packages/azul-env/tests -v
```

随机示例另开一局，发牌种子为 36，座位 0、1 的选招种子分别为 0、1。两个玩家从第一手起就在各自的合法集合里均匀抽选。这局共 6 轮、62 手，最终比分为 `[0, 6]`，胜者是座位 1。示例随后用相同发牌种子逐手回放，核对终局棋盘和结果。[随机对局示例](examples/random_game.py)

## 训练与评测分别记录什么

- **监督微调**保存示范玩家行动前的座位、公开局面、合法候选，以及它选中的 `action_id`。该编号的十进制文本就是训练目标。
- **强化学习**把每手动作记在执行它的座位名下。环境提供游戏得分和终局结果，训练端可以据此给胜者 +1、负者 −1、平局双方 0。
- **回放与评测**记录环境版本、发牌种子和双方按时间排列的实际动作编号。换座评测时用同一批种子，让每个策略各执一次先手。

砖袋、动作编号、彩墙与计分逻辑参考 Javier Zunzunegui 的 Azul 项目，已按本包的双人逐手接口改编。[上游 MIT 许可证](LICENSE.upstream)
