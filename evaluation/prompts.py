"""Prompt prefixes for evaluating the *base* model fairly (rules preamble and few-shot examples)."""

from azul_env import AzulEnv
from azul_env.text import completion_text, render_prompt

RULES = """You are playing the board game Azul against one opponent. Each turn you choose one source
(a factory F1-F5 or the center C) and one color, and take every tile of that color from it.
The other tiles of a factory are pushed to the center. You put the taken tiles on one of your
pattern lines 1-5 (line n holds n tiles of a single color) or on the floor. A line cannot take a
color that is already on the same row of your wall, or a different color than it already holds.
Tiles that do not fit fall to the floor, which costs points. When the round ends, each full line
moves one tile to the wall and scores points for every tile it touches in its row and column.
Answer with exactly one move in the form "<source> <color> <line>", for example "F2 red 3" or
"C blue floor".
"""


def fewshot_prefix(k: int = 3, teacher_spec: str = "teacher", seeds=(90001, 90002, 90003)) -> str:
    """Rules + k solved examples (positions from fixed seeds, moves from the teacher)."""
    from agents.classical import make_agent

    teacher = make_agent(teacher_spec)
    env = AzulEnv()
    parts = [RULES]
    for i in range(k):
        turn = env.reset(seeds[i % len(seeds)])
        for _ in range(3 * i):  # vary the position a little
            turn = env.step(teacher.act(turn))
        move = teacher.act(turn)
        parts.append(f"Example {i + 1}:\n" + render_prompt(turn["observation"], turn["current_player"])
                     + completion_text(move))
    parts.append("Now your game:\n")
    return "\n".join(parts)


def rules_prefix() -> str:
    return RULES + "\n"
