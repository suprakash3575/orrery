"""Tests for scripts/check_sft_split.py, the check of a whole O2 split.

Each test writes six tiny run directories by hand, one per game-mix lineup,
runs the whole split check on them, and reads the report it writes. The split
check never counts tokens itself (it reads them from each run's
check-report.json), so no tokenizer is needed.

The correct split, with numbers small enough to check by hand. Run i plays
seeds [2i, 2i + 2), so no two runs share a seed:

| lineup           | seeds    | weight | planned | examples | share | tokens | share |
|------------------|----------|--------|---------|----------|-------|--------|-------|
| v2               | [0, 2)   | 3      | 10.0%   | 4        | 10.0% | 300    | 15.0% |
| v2|random|random | [2, 4)   | 4      | 13.3%   | 6        | 15.0% | 200    | 10.0% |
| random|v2|random | [4, 6)   | 4      | 13.3%   | 6        | 15.0% | 200    | 10.0% |
| random|random|v2 | [6, 8)   | 4      | 13.3%   | 4        | 10.0% | 200    | 10.0% |
| v2-epsilon       | [8, 10)  | 9      | 30.0%   | 12       | 30.0% | 600    | 30.0% |
| random           | [10, 12) | 6      | 20.0%   | 8        | 20.0% | 500    | 25.0% |
| split total      |          | 30     | 100.0%  | 40       |       | 2,000  |       |

For example, v2|random|random has 6 of the split's 40 examples (6 / 40 =
15.0%) but only 200 of its 2,000 tokens (200 / 2,000 = 10.0%).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orrery.paths import REPOSITORY_ROOT
from orrery.sft.sequence import PROMPT_VERSION
from orrery.sft.tokenizer import TOKEN_LIMIT, TOKENIZER_REPO, TOKENIZER_REVISION
from scripts.check_sft_dataset import (
    BOARD_FORMAT,
    DEFAULT_CONFIG,
    EXAMPLES_FILE,
    GAMES_FILE,
    MANIFEST_FILE,
    REPORT_JSON_FILE,
)
from scripts.check_sft_split import (
    GAME_MIX,
    INCOMPLETE_MESSAGE,
    WEIGHT_TOTAL,
    Lineup,
    check_split,
    main,
)
from scripts.sft_split_report import SPLIT_REPORT_JSON_FILE, SPLIT_REPORT_MARKDOWN_FILE

# SEEDS_PER_RUN is how many seeds each run plays; run i starts at seed
# i * SEEDS_PER_RUN.
SEEDS_PER_RUN = 2

# TOTALS is each lineup's (examples, tokens), in GAME_MIX order: the table in
# this file's docstring.
TOTALS = [(4, 300), (6, 200), (6, 200), (4, 200), (12, 600), (8, 500)]


def write_run(run_dir: Path, lineup: Lineup, seed_start: int, examples: int, tokens: int) -> None:
    """Write one correct run directory, as opponentcheck and the dataset check would.

    - examples.jsonl: `examples` short lines. The split check only hashes
      this file, so the lines' content doesn't matter.
    - games.jsonl: one completed game record per seat for each seed.
    - manifest.json: the run's lineup, seeds, example count and SHA-256.
    - check-report.json: a passed dataset check of these exact files,
      counted with today's tokenizer, so the split check accepts it (see
      write_report).
    """

    run_dir.mkdir(parents=True, exist_ok=True)
    examples_bytes = "".join(json.dumps({"line": number}) + "\n" for number in range(examples)).encode()
    (run_dir / EXAMPLES_FILE).write_bytes(examples_bytes)
    sha256 = hashlib.sha256(examples_bytes).hexdigest()

    games = [
        {"seed": seed, "seat": seat, "status": "completed", "finish_turn": 100}
        for seed in range(seed_start, seed_start + SEEDS_PER_RUN)
        for seat in range(4)
    ]
    write_games(run_dir, games)

    manifest = {
        "seed_start": seed_start,
        "seeds": SEEDS_PER_RUN,
        "examples": examples,
        "opponent": lineup.opponent,
        "examples_sha256": sha256,
        "board_format": BOARD_FORMAT,
    }
    (run_dir / MANIFEST_FILE).write_text(json.dumps(manifest))
    write_report(run_dir, tokens, usual_longest(examples, tokens))


def usual_longest(examples: int, tokens: int) -> int | None:
    """A longest-example length that fits a run's example count and token total.

    The total divided by the example count, rounded up. The split check
    requires longest + examples - 1 <= tokens <= examples * longest, and this
    fits every run in the docstring's table. Example: 300 tokens over 4
    examples gives 75, and 75 + 3 = 78 <= 300 <= 4 * 75 = 300. An empty run
    has no longest example: None, written to JSON as null.
    """

    return None if examples == 0 else -(-tokens // examples)


def write_report(run_dir: Path, tokens: int, longest: int | None) -> None:
    """Write the check-report.json a passing dataset check of the run's files would.

    tokens and longest are the report's tokens_total and tokens_longest.

    It records the fingerprints of examples.jsonl, manifest.json and
    games.jsonl as they are on disk now. Calling it again after changing
    one of those files is like running the dataset check again: the report
    then describes the changed file. Leaving it out is like changing the
    file after the check, which the split check must notice.
    """

    manifest = json.loads((run_dir / MANIFEST_FILE).read_text())
    report = {
        "passed": True,
        "split": "train",
        "tokenizer_repo": TOKENIZER_REPO,
        "tokenizer_revision": TOKENIZER_REVISION,
        "prompt_version": PROMPT_VERSION,
        "token_limit": TOKEN_LIMIT,
        "examples": manifest["examples"],
        "examples_sha256": sha256_of(run_dir / EXAMPLES_FILE),
        "manifest_sha256": sha256_of(run_dir / MANIFEST_FILE),
        "games_sha256": sha256_of(run_dir / GAMES_FILE),
        "tokens_total": tokens,
        "tokens_longest": longest,
    }
    (run_dir / REPORT_JSON_FILE).write_text(json.dumps(report))


def recheck(run_dir: Path) -> None:
    """Rewrite a run's report for its files as they are now, keeping its token counts.

    Used by cases that break the games on purpose: the dataset check is
    pictured as having run on the broken file, so only the split check's own
    checks can catch the problem.
    """

    report = json.loads((run_dir / REPORT_JSON_FILE).read_text())
    write_report(run_dir, report["tokens_total"], report["tokens_longest"])


def write_split(root: Path) -> list[Path]:
    """Write the six correct runs from the docstring's table; return their directories.

    Each directory is named after its lineup, with "|" turned into "-":
    root/train/v2, root/train/v2-random-random, and so on.
    """

    run_dirs = []
    for index, (lineup, (examples, tokens)) in enumerate(zip(GAME_MIX, TOTALS, strict=True)):
        run_dir = root / "train" / lineup.name.replace("|", "-")
        write_run(run_dir, lineup, index * SEEDS_PER_RUN, examples, tokens)
        run_dirs.append(run_dir)
    return run_dirs


def read_games(run_dir: Path) -> list[dict[str, Any]]:
    """Read a run's games.jsonl, one record per line."""

    return [json.loads(line) for line in (run_dir / GAMES_FILE).read_text().splitlines()]


def write_games(run_dir: Path, games: list[dict[str, Any]]) -> None:
    """Write a run's games.jsonl, one record per line."""

    (run_dir / GAMES_FILE).write_text("".join(json.dumps(game) + "\n" for game in games))


def run_split_check(run_dirs: list[Path], out_dir: Path) -> tuple[bool, dict[str, Any], str]:
    """Run the split check; return whether it passed, and the two report files."""

    passed = check_split(run_dirs, "train", out_dir, DEFAULT_CONFIG)
    saved = json.loads((out_dir / SPLIT_REPORT_JSON_FILE).read_text())
    markdown = (out_dir / SPLIT_REPORT_MARKDOWN_FILE).read_text()
    return passed, saved, markdown


def test_correct_split_passes(tmp_path: Path) -> None:
    """Six correct runs pass, and the report holds the hand-worked shares."""

    run_dirs = write_split(tmp_path)

    passed, saved, markdown = run_split_check(run_dirs, tmp_path / "reports")

    assert passed
    assert saved["passed"] is True
    assert saved["failure_count"] == 0
    assert saved["failures"] == []
    # Each lineup is matched to its own directory, in game-mix order, with the
    # SHA-256 of the examples.jsonl it accepted there.
    assert saved["runs"] == [
        {
            "name": lineup.name,
            "directory": str(run_dir),
            "examples_sha256": hashlib.sha256((run_dir / "examples.jsonl").read_bytes()).hexdigest(),
        }
        for lineup, run_dir in zip(GAME_MIX, run_dirs)
    ]

    # The split's totals: 4 + 6 + 6 + 4 + 12 + 8 = 40 examples, and
    # 300 + 200 + 200 + 200 + 600 + 500 = 2,000 tokens.
    assert saved["split_examples"] == 40
    assert saved["split_tokens"] == 2_000
    shares = saved["shares"]
    assert [row["name"] for row in shares] == [lineup.name for lineup in GAME_MIX]
    assert [(row["examples"], row["tokens"]) for row in shares] == TOTALS
    # Planned: each weight out of 30. Actual: each lineup's examples out of
    # 40, and its tokens out of 2,000 (see the docstring's table).
    assert [row["planned_seed_share"] for row in shares] == pytest.approx(
        [3 / 30, 4 / 30, 4 / 30, 4 / 30, 9 / 30, 6 / 30]
    )
    assert [row["example_share"] for row in shares] == pytest.approx([0.10, 0.15, 0.15, 0.10, 0.30, 0.20])
    assert [row["token_share"] for row in shares] == pytest.approx([0.15, 0.10, 0.10, 0.10, 0.30, 0.25])

    # The Markdown table has the plan's three share columns, with the raw
    # counts beside them. The lineup's "|" is escaped, so v2|random|random
    # stays in one cell instead of spilling into three columns.
    assert markdown.startswith("# SFT split check: train — PASSED\n")
    assert (
        "| Lineup | Planned share of seeds | Examples | Actual share of examples "
        "| Tokens | Actual share of tokens |"
    ) in markdown
    assert "| v2\\|random\\|random | 13.3% | 6 | 15.0% | 200 | 10.0% |" in markdown
    assert "| Split total | 100.0% | 40 | 100.0% | 2,000 | 100.0% |" in markdown


def sha256_of(path: Path) -> str:
    """The hex SHA-256 of a file's bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def out_of_date(run_dir: Path, reason: str) -> str:
    """The failure check_reports records for a report it rejects for one reason."""

    return f"{run_dir}: report is out of date: run check_sft_dataset.py again ({reason})"


def overlapping_seeds(run_dirs: list[Path]) -> list[str]:
    """Move the second run to seeds [1, 3), so it shares seed 1 with the first run's [0, 2).

    Its games and report are rewritten to match, so the overlap is the only
    problem.
    """

    examples, tokens = TOTALS[1]
    write_run(run_dirs[1], GAME_MIX[1], 1, examples, tokens)
    return [f"{run_dirs[0]} [0, 2) and {run_dirs[1]} [1, 3) share seeds [1, 2)"]


def seat_missing(run_dirs: list[Path]) -> list[str]:
    """Remove seed 0, seat 3's game record from the first run (and check it again)."""

    games = [game for game in read_games(run_dirs[0]) if (game["seed"], game["seat"]) != (0, 3)]
    write_games(run_dirs[0], games)
    recheck(run_dirs[0])
    return [f"{run_dirs[0]} seed 0: seat 3 has no game record"]


def seat_recorded_twice(run_dirs: list[Path]) -> list[str]:
    """Add a second copy of seed 0, seat 1's game record to the first run (and check it again)."""

    games = read_games(run_dirs[0])
    games.append({"seed": 0, "seat": 1, "status": "completed", "finish_turn": 100})
    write_games(run_dirs[0], games)
    recheck(run_dirs[0])
    return [f"{run_dirs[0]} seed 0: seat 1 has 2 game records"]


def failed_game(run_dirs: list[Path]) -> list[str]:
    """Mark seed 0, seat 2's game in the first run as failed (and check it again)."""

    games = read_games(run_dirs[0])
    for game in games:
        if (game["seed"], game["seat"]) == (0, 2):
            game["status"] = "failed"
    write_games(run_dirs[0], games)
    recheck(run_dirs[0])
    return [f"{run_dirs[0]} seed 0: seat 2's game is 'failed', not completed"]


def examples_changed_after_check(run_dirs: list[Path]) -> list[str]:
    """Add a line to the first run's examples.jsonl after its check-report.json was written.

    The manifest and the report both still describe the old file, so the
    only difference is the file's SHA-256 as it is now.
    """

    examples_file = run_dirs[0] / EXAMPLES_FILE
    old_sha256 = sha256_of(examples_file)
    with examples_file.open("a") as file:
        file.write(json.dumps({"line": "added later"}) + "\n")
    reason = f"{EXAMPLES_FILE} SHA-256 is now {sha256_of(examples_file)}, but the manifest says {old_sha256}"
    return [out_of_date(run_dirs[0], reason)]


def games_changed_after_check(run_dirs: list[Path]) -> list[str]:
    """Shorten one game in the first run's games.jsonl after its check-report.json was written.

    Seed 0, seat 0's game now ends after turn 2 (finish_turn 3), so any of
    its examples from turn 3 on would lie past the end of the game. The
    dataset check passed on the old file; the split check must not reuse
    that verdict for the new one. Every seat is still recorded and
    completed, so only the games fingerprint can catch it.
    """

    old_sha256 = sha256_of(run_dirs[0] / GAMES_FILE)
    games = read_games(run_dirs[0])
    games[0]["finish_turn"] = 3
    write_games(run_dirs[0], games)
    new_sha256 = sha256_of(run_dirs[0] / GAMES_FILE)
    reason = f"{GAMES_FILE} SHA-256 is now {new_sha256}, but the report says {old_sha256!r}"
    return [out_of_date(run_dirs[0], reason)]


def opponents_swapped_after_check(run_dirs: list[Path]) -> list[str]:
    """Swap the opponents in two runs' manifests after both were checked.

    The second and third runs (v2|random|random and random|v2|random) trade
    opponents. Each lineup still has exactly one run, so without the
    manifest fingerprint each run would pass and its tokens would be
    credited to the other lineup. Both reports must be rejected instead.
    """

    expected = []
    first, second = run_dirs[1], run_dirs[2]
    manifests = [json.loads((run_dir / MANIFEST_FILE).read_text()) for run_dir in (first, second)]
    manifests[0]["opponent"], manifests[1]["opponent"] = manifests[1]["opponent"], manifests[0]["opponent"]
    for run_dir, manifest in zip((first, second), manifests, strict=True):
        old_sha256 = sha256_of(run_dir / MANIFEST_FILE)
        (run_dir / MANIFEST_FILE).write_text(json.dumps(manifest))
        new_sha256 = sha256_of(run_dir / MANIFEST_FILE)
        reason = f"{MANIFEST_FILE} SHA-256 is now {new_sha256}, but the report says {old_sha256!r}"
        expected.append(out_of_date(run_dir, reason))
    return expected


# Each case breaks one thing in an otherwise correct split, and returns the
# failures the check must report, in the order it reports them.
FAILURE_CASES = [
    pytest.param(overlapping_seeds, id="overlapping-seed-ranges"),
    pytest.param(seat_missing, id="seed-missing-one-seat"),
    pytest.param(seat_recorded_twice, id="seat-recorded-twice"),
    pytest.param(failed_game, id="failed-game-record"),
    pytest.param(examples_changed_after_check, id="examples-changed-after-check"),
    pytest.param(games_changed_after_check, id="games-changed-after-check"),
    pytest.param(opponents_swapped_after_check, id="manifest-opponents-swapped-after-check"),
]


@pytest.mark.parametrize("break_split", FAILURE_CASES)
def test_problem_fails_and_is_named(tmp_path: Path, break_split: Callable[[list[Path]], list[str]]) -> None:
    """One broken thing fails the split with exactly the failures naming it."""

    run_dirs = write_split(tmp_path)
    expected = break_split(run_dirs)

    passed, saved, markdown = run_split_check(run_dirs, tmp_path / "reports")

    # Exactly these failures: a check that also reported something else, or
    # reported the same problem twice, would fail here.
    assert not passed
    assert saved["passed"] is False
    assert saved["failures"] == expected
    # The report is written even though the check failed.
    assert markdown.startswith("# SFT split check: train — FAILED\n")


@pytest.mark.parametrize(
    ("tokens", "accepted"),
    [
        pytest.param(102, False, id="below-longest-plus-one-token-each"),
        pytest.param(103, True, id="longest-plus-one-token-each"),
        pytest.param(400, True, id="every-example-at-the-longest"),
        pytest.param(401, False, id="above-every-example-at-the-longest"),
    ],
)
def test_token_total_bounds(tmp_path: Path, tokens: int, accepted: bool) -> None:
    """A run's tokens_total must be possible for its example count and longest example.

    The first run has 4 examples, and its report says the longest is 100
    tokens. The smallest possible total is that one example plus 3 of 1
    token each (the end token alone): 100 + 3 = 103. The largest is all 4 at
    100: 400. The longest stays 100 in every case, so only the total
    changes and the bounds stay 103 to 400.
    """

    run_dirs = write_split(tmp_path)
    write_report(run_dirs[0], tokens, longest=100)

    passed, saved, _ = run_split_check(run_dirs, tmp_path / "reports")

    if accepted:
        assert passed
        assert saved["shares"][0]["tokens"] == tokens
    else:
        reason = (
            f"tokens_total is {tokens:,}, but 4 examples with the longest at 100 tokens must have 103 to 400"
        )
        assert not passed
        assert saved["failures"] == [out_of_date(run_dirs[0], reason)]


def test_longest_over_the_limit_fails(tmp_path: Path) -> None:
    """A longest example over TOKEN_LIMIT can't come from a passing check.

    The message shows the value with repr (!r), not with thousands
    separators, so a malformed value such as the text "100" would still show
    its quotes.
    """

    run_dirs = write_split(tmp_path)
    write_report(run_dirs[0], 300, longest=TOKEN_LIMIT + 1)

    passed, saved, _ = run_split_check(run_dirs, tmp_path / "reports")

    reason = f"tokens_longest is {TOKEN_LIMIT + 1}, not between 1 and {TOKEN_LIMIT:,}"
    assert reason == "tokens_longest is 24577, not between 1 and 24,576"
    assert not passed
    assert saved["failures"] == [out_of_date(run_dirs[0], reason)]


@pytest.mark.parametrize(
    "remove_key",
    [pytest.param(False, id="explicit-null-passes"), pytest.param(True, id="missing-key-fails")],
)
def test_empty_run_tokens_longest(tmp_path: Path, remove_key: bool) -> None:
    """An empty run's report passes with "tokens_longest": null, and fails without the key.

    The first run is rewritten with 0 examples and 0 tokens, so its report
    holds "tokens_longest": null, as the dataset check writes for a run with
    no examples. report.get() can't tell that null from a missing key, so
    this pair checks that the split check looks for the key itself.
    """

    run_dirs = write_split(tmp_path)
    write_run(run_dirs[0], GAME_MIX[0], 0, examples=0, tokens=0)
    report_path = run_dirs[0] / REPORT_JSON_FILE
    report = json.loads(report_path.read_text())
    assert report["tokens_longest"] is None
    if remove_key:
        del report["tokens_longest"]
        report_path.write_text(json.dumps(report))

    passed, saved, _ = run_split_check(run_dirs, tmp_path / "reports")

    if remove_key:
        assert not passed
        assert saved["failures"] == [out_of_date(run_dirs[0], "tokens_longest is missing")]
    else:
        assert passed
        first = saved["shares"][0]
        assert (first["examples"], first["tokens"]) == (0, 0)
        assert (first["example_share"], first["token_share"]) == (0.0, 0.0)


def test_unfinished_rerun_replaces_a_passing_report(tmp_path: Path) -> None:
    """A rerun that stops before the split check leaves no PASSED report behind.

    make sft-check marks the report "did not finish" before checking any
    run. Here a passing check writes its report, then the mark is written
    into the same folder, as a rerun does before stopping at a failed run.
    """

    out_dir = tmp_path / "reports"
    passed, _, _ = run_split_check(write_split(tmp_path), out_dir)
    assert passed

    assert main(["--split", "train", "--out", str(out_dir), "--mark-incomplete"]) == 0

    saved = json.loads((out_dir / SPLIT_REPORT_JSON_FILE).read_text())
    markdown = (out_dir / SPLIT_REPORT_MARKDOWN_FILE).read_text()
    assert saved["passed"] is False
    assert saved["failures"] == [INCOMPLETE_MESSAGE]
    assert saved["shares"] is None
    assert markdown.startswith("# SFT split check: train — FAILED\n")
    assert INCOMPLETE_MESSAGE in markdown


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
@pytest.mark.parametrize("split", ["train", "validation"])
def test_make_uses_same_dataset_for_inputs_and_report(tmp_path: Path, split: str) -> None:
    dataset = tmp_path / "teacher-v2"
    run = dataset / split / "v2"
    run.mkdir(parents=True)

    # A dry run expands the paths without loading the tokenizer or changing reports.
    result = subprocess.run(
        ["make", "-n", "sft-check", f"SPLIT={split}", f"SFT_DATASET={dataset}"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"--out {dataset / 'reports' / split} {run}" in result.stdout


@pytest.mark.skipif(shutil.which("make") is None, reason="needs make")
def test_make_rerun_with_no_runs_leaves_no_passing_report(tmp_path: Path) -> None:
    """A make sft-check rerun whose RUNS matches nothing replaces a PASSED report.

    The first check passes and writes PASSED. The rerun's RUNS matches no
    folder, as when the run folders were moved away. It must stop for that
    reason, and both report files must then say the check did not finish.

    This runs make itself, not the marker function, because the bug was in
    the order of the Makefile's lines. No tokenizer is needed: make stops
    before any dataset check.
    """

    out_dir = tmp_path / "reports"
    passed, _, _ = run_split_check(write_split(tmp_path), out_dir)
    assert passed

    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "sft-check",
            "SPLIT=train",
            f"RUNS={tmp_path}/moved-away/*",
            f"SFT_OUT={out_dir}",
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        # make is expected to fail here; the exit code is checked below.
        check=False,
    )

    assert result.returncode == 2
    # The right failure: make returns 2 for any failed recipe line.
    assert "matched no run directories" in result.stderr
    saved = json.loads((out_dir / SPLIT_REPORT_JSON_FILE).read_text())
    assert saved["passed"] is False
    assert saved["failures"] == [INCOMPLETE_MESSAGE]
    # The Markdown was the other stale file in the original finding.
    markdown = (out_dir / SPLIT_REPORT_MARKDOWN_FILE).read_text()
    assert markdown.startswith("# SFT split check: train — FAILED\n")


def test_game_mix_opponents_match_go() -> None:
    """Each lineup's opponent text is exactly what Go records in a manifest.

    Go's Lineup.String (mlenv/lineup.go) writes a lineup with the same bot in
    every seat as that bot's spec once, and any other lineup as the three
    specs joined by "|". join_seats copies that rule. The strings are written
    out in full here, not built from the same constants, so a drift between
    the two rules fails this test instead of quietly matching no real run.
    """

    v2 = "heuristic-v2:candidates=4,enemy_bonus=1,margin=0.1"
    v2_epsilon = "heuristic-v2:candidates=4,enemy_bonus=1,epsilon=0.5,margin=0.1"
    random = "random-v1:launch_probability=0.3,max_fraction=0.8,min_fraction=0.2"

    assert [(lineup.name, lineup.opponent, lineup.weight) for lineup in GAME_MIX] == [
        ("v2", v2, 3),
        ("v2|random|random", f"{v2}|{random}|{random}", 4),
        ("random|v2|random", f"{random}|{v2}|{random}", 4),
        ("random|random|v2", f"{random}|{random}|{v2}", 4),
        ("v2-epsilon", v2_epsilon, 9),
        ("random", random, 6),
    ]
    assert WEIGHT_TOTAL == 30


def test_missing_lineup_has_no_shares(tmp_path: Path) -> None:
    """A split with one lineup's run left out fails, and shows no share table.

    Shares of a split with a lineup missing would be shares of the wrong
    total: they would look right but be wrong. So there are none.
    """

    run_dirs = write_split(tmp_path)
    # GAME_MIX[4] is v2-epsilon.
    without_epsilon = [run_dir for run_dir in run_dirs if run_dir.name != "v2-epsilon"]

    passed, saved, markdown = run_split_check(without_epsilon, tmp_path / "reports")

    assert not passed
    assert saved["failures"] == ["lineup v2-epsilon has no run directory"]
    assert saved["shares"] is None
    assert saved["split_examples"] is None
    assert saved["split_tokens"] is None
    assert "Not worked out: the split's totals need an accepted run for every lineup" in markdown
