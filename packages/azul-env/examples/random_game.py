"""Run two seeded random players to completion, then replay their action IDs."""

from random import Random

from azul_env import AzulEnv


def main() -> None:
    game_seed = 36
    player_seeds = (0, 1)
    players = [Random(seed) for seed in player_seeds]
    env = AzulEnv()
    turn = env.reset(seed=game_seed)
    actions = []
    while not turn["terminated"]:
        seat = turn["current_player"]
        assert seat is not None
        action_id = players[seat].choice(turn["legal_action_ids"])
        actions.append(action_id)
        turn = env.step(action_id)

    replay = AzulEnv()
    replayed = replay.reset(seed=game_seed)
    for action_id in actions:
        replayed = replay.step(action_id)
    if replayed != turn:
        raise AssertionError("Replay produced a different final board or result")

    result = turn["result"]
    assert result is not None
    print(f"game_seed={game_seed} player_seeds={player_seeds}")
    print(f"rounds={turn['observation']['round_number']} turns={len(actions)}")
    print(f"scores={result['scores']} winners={result['winners']} replay=OK")


if __name__ == "__main__":
    main()
