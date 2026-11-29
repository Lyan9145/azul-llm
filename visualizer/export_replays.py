"""Export real AzulEnv turns for the offline browser board."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from random import Random

from azul_env import AzulEnv
from azul_env.game.action import ACTIONS, CENTER
from azul_env.game.tiles import FLOOR_PENALTIES, WALL_PATTERN


def record(seed: int, action_ids: Iterable[int] | None = None) -> dict:
    game = AzulEnv()
    turn = game.reset(seed)
    supplied = iter(action_ids) if action_ids is not None else None
    players = (Random(0), Random(1))
    frames = []
    move = None
    while True:
        frames.append({
            "board": turn["observation"],
            "toPlay": turn["current_player"],
            "legalCount": len(turn["legal_action_ids"]),
            "result": turn["result"],
            "move": move,
        })
        if supplied is not None:
            try:
                action_id = next(supplied)
            except StopIteration:
                break
        elif turn["terminated"]:
            break
        else:
            action_id = players[turn["current_player"]].choice(turn["legal_action_ids"])

        before = turn
        turn = game.step(action_id)
        action = ACTIONS[action_id]
        board = before["observation"]
        source = board["center"] if action.source_id == CENTER else board["factories"][action.source_id]
        move = {
            "id": action_id,
            "seat": before["current_player"],
            "source": action.source_id,
            "color": action.tile_color.value,
            "count": source[action.tile_color.value],
            "target": action.target_line,
        }
    return {"seed": seed, "frames": frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument("--actions", nargs="+", type=int, help="Replay a specific sequence of action IDs")
    args = parser.parse_args()
    data = {
        "matchLabel": "随机对局" if args.actions is None else "指定棋谱",
        "wall": [[color.value for color in row] for row in WALL_PATTERN],
        "penalties": list(FLOOR_PENALTIES),
        "games": {"match": record(args.seed, args.actions)},
    }
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    Path(__file__).with_name("replays.js").write_text("window.AZUL_REPLAYS = " + encoded + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
