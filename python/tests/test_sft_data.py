"""Tests for reading a checked SFT split and batching it (orrery/llm/data.py)."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from orrery.llm.data import (
    CURRENT_COUNTING,
    Example,
    SplitRefused,
    cut_into_updates,
    epoch_updates,
    fill_batches,
    load_examples,
    make_batch,
    read_checked_split,
)
from orrery.llm.sequence import SEPARATOR
from scripts import sft_batches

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


def write_checked_run(run_dir: Path, split: str, move: str | None) -> str:
    """Write one run's examples and the check-report.json a passing dataset check leaves.

    The run holds one example, the board "ab" and the given move, or none
    when move is None: the checks allow an empty run. Returns the SHA-256 of
    examples.jsonl, as the check report records it.
    """

    if move is None:
        data = b""
    else:
        line = json.dumps({"seed": 12, "seat": 2, "turn": 37, "board": "ab", "move": move})
        data = (line + "\n").encode("utf-8")
    (run_dir / "examples.jsonl").write_bytes(data)
    sha256 = hashlib.sha256(data).hexdigest()
    write_json(run_dir / "check-report.json", {"passed": True, "split": split, "examples_sha256": sha256})
    return sha256


def write_passing_split(root: Path, move: str | None = "hold") -> Path:
    """Write one run and the reports a passing check leaves, as make sft-check would.

    The run holds one example, the board "ab" and the move (by default
    "hold"), or none when move is None. The split report records the
    current counting settings, as the split check does. Returns the path of
    split-report.json; the run is in root/"run".
    """

    run_dir = root / "run"
    run_dir.mkdir()
    sha256 = write_checked_run(run_dir, "train", move)
    report_path = root / "split-report.json"
    write_json(
        report_path,
        {
            "passed": True,
            "split": "train",
            **CURRENT_COUNTING,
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
        board="a",
        move="hold",
    )


def test_checked_split_records_exact_report_bytes(tmp_path):
    path = write_passing_split(tmp_path)
    original = path.read_bytes()
    split = read_checked_split(path, expected="train")
    # A trailing newline changes the file even though the parsed JSON is identical.
    path.write_bytes(original + b"\n")
    assert split.report_sha256 == hashlib.sha256(original).hexdigest()
    assert read_checked_split(path, expected="train").report_sha256 != split.report_sha256


def test_mask_covers_answer_and_end_token(tmp_path, stub_tokenizer):
    # Through the whole path a split takes: read the checked split, build its
    # sequences, batch them.
    split = read_checked_split(write_passing_split(tmp_path), expected="train")
    examples = load_examples(split, stub_tokenizer)
    assert (examples[0].board, examples[0].move) == ("ab", "hold")
    batch = make_batch(examples, PAD_ID)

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


def test_epoch_updates_repeat_without_changing_input():
    examples = [example(n) for n in range(3, 21)]
    original = examples.copy()
    random.seed(1)
    first = epoch_updates(examples, 30, seed=7, epoch=0, window=4)
    random.seed(2)
    assert first == epoch_updates(examples, 30, seed=7, epoch=0, window=4)
    assert first != epoch_updates(examples, 30, seed=7, epoch=1, window=4)
    assert examples == original
    assert sorted(e.length for group in first for e in group) == list(range(3, 21))


@pytest.mark.parametrize(
    ("lengths", "sizes"),
    [
        ([], []),
        ([40, 40, 40, 40], [2, 2]),
        ([40, 40, 10], [2, 1]),
        ([40, 100, 40], [1, 1, 1]),
    ],
)
def test_cut_into_updates_preserves_whole_examples(lengths, sizes):
    examples = [example(n) for n in lengths]
    updates = cut_into_updates(examples, 80)
    assert [len(group) for group in updates] == sizes
    assert [item for group in updates for item in group] == examples


def test_window_sorting_reduces_padding():
    examples = [example(n) for n in (400, 420, 580, 600)]
    # Seed 7 shuffles to 600, 420, 400, 580. Sorting before cutting
    # pairs 400 with 420 and 580 with 600. The final shuffle swaps them.
    updates = epoch_updates(examples, 1180, seed=7, epoch=0, window=4)
    assert updates == [examples[2:], examples[:2]]
    assert sum(make_batch(group, PAD_ID).padding_tokens for group in updates) == 40


def test_updates_continue_across_alternating_windows():
    examples = [example(n) for n in range(400, 480, 10)]
    # The first window totals 1,790. Its last row (470) is followed
    # by the longest row of the next window (450), filling 2,240 exactly.
    updates = epoch_updates(examples, 2240, seed=7, epoch=0, window=4)
    assert [[e.length for e in group] for group in updates] == [[420, 440, 460, 470, 450], [430, 410, 400]]


def test_epoch_updates_rejects_zero_window():
    with pytest.raises(ValueError, match="window"):
        epoch_updates([], 100, seed=7, epoch=0, window=0)


def test_updates_do_not_depend_on_batch_budget():
    examples = [example(n) for n in range(400, 480, 10)]
    updates = epoch_updates(examples, 1800, seed=7, epoch=0, window=4)
    for budget, count in [(1000, 2), (2000, 1)]:
        groups = []
        for update in updates:
            batches = fill_batches(update, budget, PAD_ID)
            assert len(batches) == count
            groups.append([sum(row) for batch in batches for row in batch.attention_mask])
        assert groups == [[420, 440, 460, 470], [400, 410, 430, 450]]


def test_real_tokens_exclude_padding():
    # Rows A and B of the plan's padding example. B's end token and its
    # padding are both PAD_ID, as with Qwen3.
    a = Example(
        seed=0, seat=0, turn=0, input_ids=(1, 2, 3, 4, PAD_ID), board="a", move="hold", first_answer_token=3
    )
    b = Example(
        seed=1, seat=0, turn=0, input_ids=(1, 2, 3, PAD_ID), board="a", move="hold", first_answer_token=2
    )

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


def change_prompt_version(report_path: Path) -> None:
    # Only the recorded prompt version differs: the examples are untouched,
    # but they were checked with a sequence layout this code no longer builds.
    edit_json(report_path, prompt_version="prompt-v0")


def replace_run(report_path: Path) -> None:
    # Swap the run for another checked run, examples and check report together,
    # as if a validation run were copied over it. The run agrees with its own
    # check report, but not with what the split report recorded.
    write_checked_run(report_path.parent / "run", "validation", "3>7 11")


def cut_split_report_short(report_path: Path) -> None:
    # As if the disk filled up while the report was being copied.
    report_path.write_text('{"passed": tr')


def cut_check_report_short(report_path: Path) -> None:
    (report_path.parent / "run" / "check-report.json").write_text('{"passed": tr')


@pytest.mark.parametrize(
    ("break_split", "message"),
    [
        pytest.param(fail_split_report, "the split check did not pass", id="split-failed"),
        pytest.param(fail_check_report, "the dataset check did not pass", id="run-failed"),
        pytest.param(change_examples_file, "SHA-256 differs", id="file-changed"),
        pytest.param(mark_split_validation, "is the validation split, not train", id="wrong-split"),
        pytest.param(replace_run, "is not the one split-report.json recorded", id="run-replaced"),
        pytest.param(change_prompt_version, "prompt_version is 'prompt-v0'", id="prompt-changed"),
        pytest.param(
            cut_split_report_short, "split-report.json is not valid JSON", id="split-report-damaged"
        ),
        pytest.param(
            cut_check_report_short, "check-report.json is not valid JSON", id="check-report-damaged"
        ),
    ],
)
def test_refuses_failed_or_changed_split(tmp_path, break_split: Callable[[Path], None], message: str):
    report_path = write_passing_split(tmp_path)
    break_split(report_path)

    with pytest.raises(SplitRefused, match=message):
        read_checked_split(report_path, expected="train")


def test_sft_batches_reports_an_empty_split(tmp_path, monkeypatch, capsys, stub_tokenizer):
    # A checked split whose only run has no examples. The stub stands in for
    # the real tokenizer, so the test needs no download.
    report_path = write_passing_split(tmp_path, move=None)
    stub_tokenizer.pad_token_id = PAD_ID
    monkeypatch.setattr(sft_batches, "load_tokenizer", lambda: stub_tokenizer)

    status = sft_batches.main(
        [
            str(report_path),
            "--token-budget",
            "100",
            "--seed",
            "1",
            "--window",
            "10",
            "--tokens-per-update",
            "10",
        ]
    )

    # A clear message and a failing status, not a ZeroDivisionError.
    assert status == 1
    assert "the split has no examples" in capsys.readouterr().err


@pytest.mark.parametrize(("window", "target"), [("0", "10"), ("10", "0")])
def test_sft_batches_refuses_zero_before_loading(monkeypatch, capsys, window, target):
    # If the tokenizer were loaded, the bad target was only found after the
    # slow part. The report path doesn't need to exist: parsing stops first.
    def load_tokenizer():
        raise AssertionError("the tokenizer was loaded before the target was checked")

    monkeypatch.setattr(sft_batches, "load_tokenizer", load_tokenizer)

    with pytest.raises(SystemExit) as stopped:
        sft_batches.main(
            [
                "split-report.json",
                "--token-budget",
                "100",
                "--seed",
                "1",
                "--window",
                window,
                "--tokens-per-update",
                target,
            ]
        )

    # argparse exits with status 2 for a bad argument, after printing why.
    assert stopped.value.code == 2
    assert "must be at least 1, not 0" in capsys.readouterr().err
