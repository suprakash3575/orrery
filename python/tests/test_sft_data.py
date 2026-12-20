"""Tests for reading a checked SFT split and batching it (orrery/llm/data.py)."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from orrery.llm.data import (
    Example,
    SplitRefused,
    epoch_batches,
    fill_batches,
    load_examples,
    make_batch,
    read_checked_split,
    window_batches,
)
from orrery.llm.sequence import SEPARATOR

# PAD_ID is the padding token's ID in these tests. It is 0, the stub
# tokenizer's end token, because Qwen3 also pads with its end token's ID:
# the masks must still mark a real end token as real.
PAD_ID = 0


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value))


def edit_json(path: Path, **changes: object) -> None:
    """Overwrite some fields of a JSON file, keeping the rest."""

    value = json.loads(path.read_text())
    value.update(changes)
    write_json(path, value)


def write_checked_run(run_dir: Path, split: str, move: str) -> str:
    """Write one example and the check-report.json a passing dataset check leaves.

    The example is the board "ab" and the given move. Returns the SHA-256 of
    examples.jsonl, as the check report records it.
    """

    line = json.dumps({"seed": 12, "seat": 2, "turn": 37, "board": "ab", "move": move})
    data = (line + "\n").encode("utf-8")
    (run_dir / "examples.jsonl").write_bytes(data)
    sha256 = hashlib.sha256(data).hexdigest()
    write_json(run_dir / "check-report.json", {"passed": True, "split": split, "examples_sha256": sha256})
    return sha256


def write_passing_split(root: Path) -> Path:
    """Write one run and the reports a passing check leaves, as make sft-check would.

    The run holds one example: the board "ab" and the move "hold". Returns
    the path of split-report.json; the run is in root/"run".
    """

    run_dir = root / "run"
    run_dir.mkdir()
    sha256 = write_checked_run(run_dir, "train", "hold")
    report_path = root / "split-report.json"
    write_json(
        report_path,
        {
            "passed": True,
            "split": "train",
            "runs": [{"name": "v2", "directory": str(run_dir), "examples_sha256": sha256}],
        },
    )
    return report_path


def example(length: int) -> Example:
    """An example of `length` tokens whose last two are the answer: one move token, then the end token."""

    return Example(
        seed=0,
        seat=0,
        turn=0,
        input_ids=tuple(range(1, length)) + (PAD_ID,),
        first_answer_token=length - 2,
    )


def test_mask_covers_answer_and_end_token(tmp_path, stub_tokenizer):
    # Through the whole path a split takes: read the checked split, build its
    # sequences, batch them.
    split = read_checked_split(write_passing_split(tmp_path), expected="train")
    batch = make_batch(load_examples(split, stub_tokenizer), PAD_ID)

    # The stub gives one token per character: "ab" + "\nmove:\n" is 9 tokens,
    # then "hold" is 4, then the end token. Graded: the move and the end token.
    prompt = len("ab" + SEPARATOR)
    assert batch.loss_mask == [[0] * prompt + [1] * 5]


def test_batches_stay_under_token_budget():
    # The six examples of the plan's sorting example, in shuffled order:
    # A 1,900, B 600, C 1,850, D 700, E 1,800, F 650, with a budget of 4,000.
    examples = [example(n) for n in (1900, 600, 1850, 700, 1800, 650)]

    batches = fill_batches(examples, token_budget=4000, pad_id=PAD_ID)

    # Each row's real length is the sum of its attention mask.
    assert [[sum(row) for row in b.attention_mask] for b in batches] == [
        [600, 650, 700],
        [1800, 1850],
        [1900],
    ]
    for b in batches:
        assert len(b.input_ids) * len(b.input_ids[0]) <= 4000

    # An example over the budget on its own is refused, never cut short.
    with pytest.raises(SplitRefused, match="4,911 tokens, over the 4,000 token budget"):
        fill_batches([example(4911)], token_budget=4000, pad_id=PAD_ID)


def test_same_seed_gives_same_batches():
    # Eighteen lengths and a small budget, so an epoch has several batches
    # whose order the shuffle decides. A window of 6 gives 3 windows.
    examples = [example(n) for n in range(3, 21)]

    # Reseed the global generator differently before each call: epoch_batches
    # must use its own, so the global one can't change the order.
    random.seed(1)
    first = epoch_batches(examples, token_budget=24, pad_id=PAD_ID, seed=7, epoch=0, window=6)
    random.seed(2)
    again = epoch_batches(examples, token_budget=24, pad_id=PAD_ID, seed=7, epoch=0, window=6)
    next_epoch = epoch_batches(examples, token_budget=24, pad_id=PAD_ID, seed=7, epoch=1, window=6)

    assert first == again
    assert first != next_epoch


def test_windows_keep_examples_apart():
    # The plan's example: A to H are 400 to 470 tokens, shuffled to C G A F | H B E D.
    a, b, c, d, e, f, g, h = (example(n) for n in (400, 410, 420, 430, 440, 450, 460, 470))

    batches = window_batches([c, g, a, f, h, b, e, d], window=4, token_budget=1000, pad_id=PAD_ID)

    # Window 1 gives AC and FG; window 2 gives BD and EH. A and B never share a batch.
    assert [[sum(row) for row in batch.attention_mask] for batch in batches] == [
        [400, 420],
        [450, 460],
        [410, 430],
        [440, 470],
    ]


def test_real_tokens_exclude_padding():
    # Rows A and B of the plan's padding example. B's end token and its
    # padding are both PAD_ID, as with Qwen3.
    a = Example(seed=0, seat=0, turn=0, input_ids=(1, 2, 3, 4, PAD_ID), first_answer_token=3)
    b = Example(seed=1, seat=0, turn=0, input_ids=(1, 2, 3, PAD_ID), first_answer_token=2)

    batch = make_batch([a, b], PAD_ID)

    assert (batch.real_tokens, batch.padding_tokens) == (9, 1)
    assert batch.input_ids[1] == [1, 2, 3, PAD_ID, PAD_ID]
    assert batch.attention_mask[1] == [1, 1, 1, 1, 0]
    # B's real end token stays graded; only the padding after it is 0.
    assert batch.loss_mask[1] == [0, 0, 1, 1, 0]


def fail_split_report(report_path: Path) -> None:
    edit_json(report_path, passed=False)


def fail_check_report(report_path: Path) -> None:
    edit_json(report_path.parent / "run" / "check-report.json", passed=False)


def change_examples_file(report_path: Path) -> None:
    # One extra byte after the check: the file no longer has its checked SHA-256.
    with (report_path.parent / "run" / "examples.jsonl").open("ab") as file:
        file.write(b"\n")


def mark_split_validation(report_path: Path) -> None:
    edit_json(report_path, split="validation")


def replace_run(report_path: Path) -> None:
    # Swap the run for another checked run, examples and check report together,
    # as if a validation run were copied over it. The run agrees with its own
    # check report, but not with what the split report recorded.
    write_checked_run(report_path.parent / "run", "validation", "3>7 11")


@pytest.mark.parametrize(
    ("break_split", "message"),
    [
        pytest.param(fail_split_report, "the split check did not pass", id="split-failed"),
        pytest.param(fail_check_report, "the dataset check did not pass", id="run-failed"),
        pytest.param(change_examples_file, "SHA-256 differs", id="file-changed"),
        pytest.param(mark_split_validation, "is the validation split, not train", id="wrong-split"),
        pytest.param(replace_run, "is not the one split-report.json recorded", id="run-replaced"),
    ],
)
def test_refuses_failed_or_changed_split(tmp_path, break_split: Callable[[Path], None], message: str):
    report_path = write_passing_split(tmp_path)
    break_split(report_path)

    with pytest.raises(SplitRefused, match=message):
        read_checked_split(report_path, expected="train")
