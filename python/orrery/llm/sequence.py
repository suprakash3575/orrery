"""Build the prompt-v1 training sequence from one O2 example.

A training sequence is the exact list of token IDs the model trains on:

    <board text>          the board, as the Go renderer wrote it
    <SEPARATOR>           tells the model "the move comes next"
    <move text><end>      the teacher's move, then the tokenizer's end token

The model is graded only on the part after the separator: the move and the
end token. The end token teaches it to stop once the move is written.

At play time the model gets only the board and the separator, from
build_prompt_ids(), and writes the move itself. Training builds its prompt
with that same function, so the two can never differ.

This module never imports transformers: every function takes the tokenizer
as a parameter. The tests pass a small stand-in tokenizer, so they run
without the optional `llm` dependency group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# PROMPT_VERSION names how the sequence is built. Any change to the separator,
# the end token, or how the pieces are joined needs a new version name, so a
# report or a trained model always says which layout it used.
PROMPT_VERSION = "prompt-v1"

# SEPARATOR sits between the board and the move. The board text ends at its
# last visible character, so the separator's first newline ends the board's
# last line, and its final newline puts the move on a line of its own.
SEPARATOR = "\nmove:\n"


@dataclass(frozen=True)
class TrainingSequence:
    """One example as token IDs, ready to train on."""

    # input_ids is the whole sequence: the prompt, then the move, then exactly
    # one end token.
    input_ids: tuple[int, ...]
    # first_answer_token is the position in input_ids of the move's first
    # token, which is also the number of prompt tokens. Training grades the
    # model on input_ids[first_answer_token:] only: the move and end token.
    # The model still reads the board, but is never scored on predicting it,
    # because it only ever has to choose moves, not write boards. (O3 marks
    # the earlier positions with the label -100, meaning "don't score".)
    first_answer_token: int


def build_prompt_ids(tokenizer: Any, board: str) -> list[int]:
    """Return the prompt's token IDs: the board text, then the separator.

    This is exactly what the O3.1 player gives the model before it writes a
    move. add_special_tokens=False stops the tokenizer adding tokens of its
    own, such as a start token, so the IDs are those of the text alone.
    """

    return list(tokenizer.encode(board + SEPARATOR, add_special_tokens=False))


def build_training_sequence(tokenizer: Any, board: str, move: str) -> TrainingSequence:
    """Return the training sequence for one (board, move) example.

    The prompt and the move are encoded separately, then joined. Encoding the
    joined text in one call could merge characters across the boundary into
    one token, and then no token position would mark exactly where the move
    starts.
    """

    # Some base tokenizers define no end token. Training without one would
    # teach the model to never stop, so refuse to build a sequence at all.
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError(f"tokenizer {tokenizer.name_or_path} has no end token")

    prompt_ids = build_prompt_ids(tokenizer, board)
    move_ids = list(tokenizer.encode(move, add_special_tokens=False))
    return TrainingSequence(
        input_ids=tuple(prompt_ids + move_ids + [eos]),
        first_answer_token=len(prompt_ids),
    )
