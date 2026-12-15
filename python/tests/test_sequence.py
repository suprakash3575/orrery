"""Tests for the prompt-v1 training sequence (orrery/llm/sequence.py)."""

from __future__ import annotations

import pytest

from orrery.llm.sequence import SEPARATOR, build_prompt_ids, build_training_sequence

# A small board in board-text-v1. Its content does not matter to these tests,
# only that it is ordinary multi-line text ending at its last visible
# character, as the Go renderer writes it.
BOARD = "turn 37/500\norbit-rate 0.03712\nplanets\n3 me 42 p3 (512.4,301.0) orbit"


@pytest.mark.parametrize(
    "move",
    [
        pytest.param("hold", id="hold"),
        pytest.param("3>7 11\n12>9 40", id="two-launches"),
    ],
)
def test_training_sequence_encodes_prompt_and_move_separately(stub_tokenizer, move):
    sequence = build_training_sequence(stub_tokenizer, BOARD, move)

    # Exactly two encode calls, in this order, neither adding special tokens.
    # One joined call would give the same IDs with this stub, so only the
    # record shows the move was encoded on its own.
    assert stub_tokenizer.calls == [
        (BOARD + SEPARATOR, False),
        (move, False),
    ]

    prompt_ids = [ord(c) + 1 for c in BOARD + SEPARATOR]
    move_ids = [ord(c) + 1 for c in move]
    # The prompt, then the move, then exactly one end token (ID 0 in the stub,
    # which no character produces).
    assert sequence.input_ids == tuple(prompt_ids + move_ids + [0])
    assert sequence.input_ids.count(0) == 1
    assert sequence.first_answer_token == len(prompt_ids)


def test_player_prompt_matches_training_prefix(stub_tokenizer):
    # The player gives the model build_prompt_ids(); training must have trained
    # on exactly those tokens before the answer starts.
    sequence = build_training_sequence(stub_tokenizer, BOARD, "3>7 11")
    prompt = build_prompt_ids(stub_tokenizer, BOARD)

    assert tuple(prompt) == sequence.input_ids[: sequence.first_answer_token]


def test_training_sequence_refuses_tokenizer_without_end_token(stub_tokenizer):
    stub_tokenizer.eos_token_id = None

    with pytest.raises(ValueError, match="stub has no end token"):
        build_training_sequence(stub_tokenizer, BOARD, "hold")
