"""Tests for scripts/check_sft_dataset.py, the check of one O2 dataset run.

Each test writes a tiny run directory by hand (manifest.json, games.jsonl and
examples.jsonl), runs the whole check on it with the stub tokenizer, and
reads what it reports.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from orrery.llm.sequence import SEPARATOR
from orrery.llm.tokenizer import TOKEN_LIMIT
from scripts.check_sft_dataset import (
    BOARD_FORMAT,
    DEFAULT_CONFIG,
    EXAMPLES_FILE,
    GAMES_FILE,
    MANIFEST_FILE,
    REPORT_JSON_FILE,
    REPORT_MARKDOWN_FILE,
    CannotStart,
    CheckReport,
    check_dataset,
)

# OPPONENT is the run's lineup: the manifest's opponent, and every example's
# lineup unless a test changes it.
OPPONENT = "heuristic-v2:candidates=4,enemy_bonus=1,margin=0.1"

# FINISH_TURN is every game's finish_turn, so each game has turns 0 to 5 and
# its thirds are turns 0-1 (early), 2-3 (middle) and 4-5 (late).
FINISH_TURN = 6


def default_examples() -> list[dict[str, Any]]:
    """Four examples from a run of seeds [0, 2), each easy to measure by hand.

    The stub tokenizer gives one token per character, so a training sequence
    is len(board) + len(SEPARATOR) + len(move) + 1 end token, and SEPARATOR
    is 7 characters:

    | seed | seat | turn | third  | board | move     | tokens         |
    |------|------|------|--------|-------|----------|----------------|
    | 0    | 0    | 0    | early  | 10    | "hold"   | 10+7+4+1 = 22  |
    | 0    | 1    | 2    | middle | 20    | "hold"   | 20+7+4+1 = 32  |
    | 1    | 2    | 3    | middle | 30    | "3>7 11" | 30+7+6+1 = 44  |
    | 1    | 3    | 5    | late   | 40    | "3>7 11" | 40+7+6+1 = 54  |
    """

    rows = [(0, 0, 0, 10, "hold"), (0, 1, 2, 20, "hold"), (1, 2, 3, 30, "3>7 11"), (1, 3, 5, 40, "3>7 11")]
    return [
        {
            "seed": seed,
            "seat": seat,
            "turn": turn,
            "lineup": OPPONENT,
            "format": BOARD_FORMAT,
            "board": "b" * board_length,
            "move": move,
        }
        for seed, seat, turn, board_length, move in rows
    ]


def default_games() -> list[dict[str, Any]]:
    """One completed game record for every seat of seeds 0 and 1."""

    return [
        {"seed": seed, "seat": seat, "status": "completed", "finish_turn": FINISH_TURN}
        for seed in (0, 1)
        for seat in range(4)
    ]


def write_run(
    run_dir: Path,
    examples: list[dict[str, Any]],
    games: list[dict[str, Any]],
    manifest_changes: dict[str, Any] | None = None,
) -> str:
    """Write a run directory as opponentcheck would; return the examples' SHA-256.

    The manifest's example count and SHA-256 are worked out from the
    examples file actually written, so they match unless manifest_changes
    overrides them.
    """

    run_dir.mkdir(exist_ok=True)
    examples_bytes = "".join(json.dumps(example) + "\n" for example in examples).encode()
    (run_dir / EXAMPLES_FILE).write_bytes(examples_bytes)
    (run_dir / GAMES_FILE).write_text("".join(json.dumps(game) + "\n" for game in games))

    sha256 = hashlib.sha256(examples_bytes).hexdigest()
    manifest = {
        "seed_start": 0,
        "seeds": 2,
        "examples": len(examples),
        "opponent": OPPONENT,
        "examples_sha256": sha256,
        "board_format": BOARD_FORMAT,
    }
    manifest.update(manifest_changes or {})
    (run_dir / MANIFEST_FILE).write_text(json.dumps(manifest))
    return sha256


def read_report_json(run_dir: Path) -> dict[str, Any]:
    """Read the check-report.json the check wrote."""

    return json.loads((run_dir / REPORT_JSON_FILE).read_text())


def test_correct_run_passes(tmp_path: Path, stub_tokenizer) -> None:
    """A correct run passes, and its report holds the hand-worked numbers."""

    sha256 = write_run(tmp_path, default_examples(), default_games())

    report = check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)

    assert report.passed
    assert report.failure_count == 0
    assert report.failures == []
    assert report.examples == 4
    assert report.examples_sha256 == sha256
    # The fingerprints of the other two files the verdict depends on, so the
    # split check can tell later whether either changed.
    assert report.manifest_sha256 == hashlib.sha256((tmp_path / MANIFEST_FILE).read_bytes()).hexdigest()
    assert report.games_sha256 == hashlib.sha256((tmp_path / GAMES_FILE).read_bytes()).hexdigest()
    assert report.examples_measured == 4
    # The token counts, sorted: [22, 32, 44, 54] (see default_examples).
    assert report.tokens_total == 22 + 32 + 44 + 54
    # Nearest rank: the 50th percentile is position ceil(0.50 * 4) = 2, so
    # 32; the 99th is position ceil(0.99 * 4) = 4, so 54.
    assert report.tokens_median == 32
    assert report.tokens_p99 == 54
    assert report.tokens_longest == 54
    # 152 tokens over the manifest's 2 seeds.
    assert report.tokens_per_seed == 76.0
    # Two of the four moves are "hold".
    assert report.hold_share == 0.5
    assert report.examples_by_third_of_completed_game == {"early": 1, "middle": 2, "late": 1}

    # check-report.json holds every CheckReport field, in the dataclass's
    # order, with the same values as the returned report.
    saved = read_report_json(tmp_path)
    assert list(saved) == [report_field.name for report_field in fields(CheckReport)]
    assert saved["passed"] is True
    assert saved["tokens_total"] == report.tokens_total
    markdown = (tmp_path / REPORT_MARKDOWN_FILE).read_text()
    assert markdown.startswith("# SFT dataset check: train — PASSED\n")


# Each case breaks one thing in an otherwise correct run, then names the one
# failure line the check must report. The changes apply to the first example
# (seed 0, seat 0, turn 0), to its game record, and to the manifest.
# "{sha256}" in a message stands for the SHA-256 of the examples file written.
FAILURE_CASES = [
    pytest.param(
        {"seed": 1_000_000},
        {},
        {},
        "seed 1000000 (seat 0, turn 0) is outside the train split [0, 1000000)",
        id="validation-seed-in-training-file",
    ),
    pytest.param(
        {"seed": 5},
        {},
        {},
        "seed 5 (seat 0, turn 0) is outside this run's range [0, 2)",
        id="training-seed-outside-own-run",
    ),
    pytest.param(
        {},
        {},
        {"examples_sha256": "0" * 64},
        f"{EXAMPLES_FILE} SHA-256 is {{sha256}}, but the manifest says {'0' * 64}",
        id="manifest-sha256-wrong",
    ),
    pytest.param(
        {},
        {},
        {"examples": 5},
        f"{EXAMPLES_FILE} has 4 lines, but the manifest says 5",
        id="manifest-count-wrong",
    ),
    pytest.param(
        {},
        {"status": "failed"},
        {},
        "seed 0 (seat 0, turn 0): its game is 'failed', not completed",
        id="no-completed-game-record",
    ),
    pytest.param(
        {"lineup": "random-v1"},
        {},
        {},
        f"seed 0 (seat 0, turn 0): lineup 'random-v1' differs from the manifest's opponent {OPPONENT!r}",
        id="lineup-not-manifest-opponent",
    ),
    pytest.param(
        {},
        {},
        {"examples": -1},
        f"{MANIFEST_FILE}: examples must be 0 or more, not -1",
        id="manifest-negative-example-count",
    ),
]


@pytest.mark.parametrize(("example_changes", "game_changes", "manifest_changes", "expected"), FAILURE_CASES)
def test_problem_fails_and_is_named(
    tmp_path: Path,
    stub_tokenizer,
    example_changes: dict[str, Any],
    game_changes: dict[str, Any],
    manifest_changes: dict[str, Any],
    expected: str,
) -> None:
    """One broken thing fails the check with exactly one failure naming it."""

    examples = default_examples()
    examples[0].update(example_changes)
    games = default_games()
    # default_games() starts with seed 0, seat 0: the first example's game.
    games[0].update(game_changes)
    sha256 = write_run(tmp_path, examples, games, manifest_changes)

    report = check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)

    # Exactly this one failure: a check that also reported something else, or
    # reported the same problem twice, would fail here.
    assert not report.passed
    assert report.failures == [expected.format(sha256=sha256)]
    # The report is written even though the check failed.
    saved = read_report_json(tmp_path)
    assert saved["passed"] is False
    assert saved["failures"] == report.failures


def test_every_failure_is_listed(tmp_path: Path, stub_tokenizer) -> None:
    """All 101 problems are in check-report.json; the Markdown shows the first 100.

    Each example has the wrong lineup, at its own turn (0 to 100) of one long
    game, so each failure names a different example. The 101st must still be
    traceable from the JSON report.
    """

    turns = 101
    examples = [
        {
            "seed": 0,
            "seat": 0,
            "turn": turn,
            "lineup": "random-v1",
            "format": BOARD_FORMAT,
            "board": "b",
            "move": "hold",
        }
        for turn in range(turns)
    ]
    games = default_games()
    # default_games() starts with seed 0, seat 0. Make that game long enough
    # that every turn 0 to 100 is inside it, so the lineup is the only
    # problem.
    games[0]["finish_turn"] = turns
    write_run(tmp_path, examples, games)

    report = check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)

    def lineup_failure(turn: int) -> str:
        return f"seed 0 (seat 0, turn {turn}): lineup 'random-v1' differs from the manifest's opponent {OPPONENT!r}"

    assert report.failure_count == turns
    assert report.failures == [lineup_failure(turn) for turn in range(turns)]
    assert read_report_json(tmp_path)["failures"][-1] == lineup_failure(100)
    markdown = (tmp_path / REPORT_MARKDOWN_FILE).read_text()
    assert f"Showing the first 100 of 101. {REPORT_JSON_FILE} lists all of them." in markdown
    assert f"- {lineup_failure(99)}\n" in markdown
    assert lineup_failure(100) not in markdown


@pytest.mark.parametrize("tokens", [TOKEN_LIMIT, TOKEN_LIMIT + 1])
def test_token_limit_boundary(tmp_path: Path, stub_tokenizer, tokens: int) -> None:
    """A sequence of exactly TOKEN_LIMIT tokens passes; one more fails.

    The count includes the end token, so a check that forgot it would let
    the TOKEN_LIMIT + 1 case pass.
    """

    examples = default_examples()
    # The first example's move is "hold". Pad its board so the whole sequence,
    # board + SEPARATOR + "hold" + 1 end token, is exactly `tokens` long.
    examples[0]["board"] = "b" * (tokens - len(SEPARATOR) - len("hold") - 1)
    write_run(tmp_path, examples, default_games())

    report = check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)

    assert report.tokens_longest == tokens
    if tokens == TOKEN_LIMIT:
        assert report.passed
        assert report.failures == []
    else:
        assert not report.passed
        assert report.failures == [
            f"seed 0 (seat 0, turn 0) is {tokens:,} tokens, over the {TOKEN_LIMIT:,} limit"
        ]


# DIGIT_LIMIT is the digit limit the oversized-number test sets, so the test
# doesn't depend on the interpreter's own setting.
DIGIT_LIMIT = 4300


@pytest.fixture
def known_digit_limit():
    """Python's limit on digits in a whole number, set to DIGIT_LIMIT for one test.

    Python refuses to turn text with more digits than this into a whole
    number, and json.loads then raises a plain ValueError. The limit can be
    changed by the interpreter's settings, so the test sets it rather than
    assuming the default, and restores it afterwards.
    """

    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(DIGIT_LIMIT)
    yield
    sys.set_int_max_str_digits(previous)


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        pytest.param(MANIFEST_FILE, f"{MANIFEST_FILE} is invalid JSON", id="manifest"),
        pytest.param(GAMES_FILE, f"{GAMES_FILE} line 3 is not valid JSON", id="games-line-3"),
    ],
)
def test_too_long_number_cannot_start(
    tmp_path: Path, stub_tokenizer, known_digit_limit, file_name: str, expected: str
) -> None:
    """A whole number one digit over the limit stops the check with CannotStart, naming where.

    Without the fix it escaped as a traceback. For games.jsonl the bad record
    is on line 3, and the message must say so, to find the bad record.
    """

    write_run(tmp_path, default_examples(), default_games())
    too_long = '{"seeds": ' + "9" * (DIGIT_LIMIT + 1) + "}"
    path = tmp_path / file_name
    if file_name == GAMES_FILE:
        lines = path.read_text().splitlines()
        lines[2] = too_long  # line 3
        path.write_text("\n".join(lines) + "\n")
    else:
        path.write_text(too_long + "\n")

    with pytest.raises(CannotStart, match=expected):
        check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)


@pytest.mark.parametrize("missing_file", [MANIFEST_FILE, EXAMPLES_FILE])
def test_cannot_start_writes_no_report(tmp_path: Path, stub_tokenizer, missing_file: str) -> None:
    """Without the manifest or the examples there is nothing to report on."""

    write_run(tmp_path, default_examples(), default_games())
    (tmp_path / missing_file).unlink()

    with pytest.raises(CannotStart):
        check_dataset(tmp_path, "train", stub_tokenizer, DEFAULT_CONFIG)

    assert not (tmp_path / REPORT_JSON_FILE).exists()
    assert not (tmp_path / REPORT_MARKDOWN_FILE).exists()
