"""Check all the O2 dataset runs of one split together.

check_sft_dataset.py checks one run directory on its own. That cannot catch
problems between directories: two lineups' runs can each look correct while
accidentally using the same seeds. This check looks at every directory of one
split (training or validation) at once:

- exactly one directory for each lineup of the game mix;
- no two directories' seed ranges overlap, and all lie inside the split;
- every seed in each directory's range has one completed game per seat;
- each directory's check-report.json is current: it passed, and it describes
  the examples.jsonl that is there now.

It then reports each lineup's planned share of seeds next to its actual
share of examples and of tokens.

It never counts tokens itself: it reads them from each directory's
check-report.json, so it does not need the `llm` dependency group. Run it from
the python/ directory, as a module like the other scripts:

    uv run python -m scripts.check_sft_split --split train --out <report-dir> <run-dir> ...
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from orrery.config import HEURISTIC_V2_OPPONENT, LINEUP_SEPARATOR, RANDOM_V1_OPPONENT, SeedRange
from orrery.jsonio import read_json_object

# The values the dataset check counts tokens with today. Importing these
# modules does not load transformers: only load_tokenizer() does.
from orrery.llm.sequence import PROMPT_VERSION
from orrery.llm.tokenizer import TOKEN_LIMIT, TOKENIZER_REPO, TOKENIZER_REVISION

# Shared with the dataset check, so both read the same config and splits, and
# accept exactly the same run files. Importing it does not load transformers:
# only its load_tokenizer() does.
from scripts.check_sft_dataset import (
    DEFAULT_CONFIG,
    EXAMPLES_FILE,
    GAMES_FILE,
    MANIFEST_FILE,
    REPORT_JSON_FILE,
    SPLITS,
    CannotStart,
    Failures,
    RunInputs,
    SeatGame,
    check_manifest,
    format_range,
    index_games,
    is_whole_number,
    read_inputs,
)

# The report this check writes. That module never imports this one, so the
# imports run one way only.
from scripts.sft_split_report import LineupRun, LineupShare, SplitReport, write_split_report


@dataclass(frozen=True)
class Bot:
    """One opponent bot of the game mix."""

    # short_name labels the bot in failure messages and the report, such as
    # "v2": the full spec is too long to read there.
    short_name: str
    # spec is the bot in Go's canonical form: the agent type, then its
    # settings sorted by name. That is how opponentcheck writes it into a
    # manifest's opponent field, so the two can be compared as plain text.
    spec: str


# The three bots the game mix uses. Their specs come from orrery.config where
# it already has them, so the project spells each bot one way.
V2 = Bot(short_name="v2", spec=HEURISTIC_V2_OPPONENT)
# The same bot, but making a random move instead on half of its turns.
V2_EPSILON = Bot(
    short_name="v2-epsilon", spec="heuristic-v2:candidates=4,enemy_bonus=1,epsilon=0.5,margin=0.1"
)
RANDOM = Bot(short_name="random", spec=RANDOM_V1_OPPONENT)


@dataclass(frozen=True)
class Lineup:
    """One lineup of the game mix: who sits where around the teacher, and how much.

    The teacher is always standard heuristic-v2. Its three opponents are named
    by where they sit, seen from the teacher's seat, the same way opponentcheck
    seats them. Example: in

        Lineup(clockwise=V2, opposite=RANDOM, counter_clockwise=RANDOM, weight=4)

    the strong bot always sits clockwise of the teacher, and two random bots
    take the other seats. Its name is "v2|random|random", and its opponent text
    is the three specs joined the same way.
    """

    # The bots in the three opponent seats, clockwise, opposite and
    # counter-clockwise of the teacher.
    clockwise: Bot
    opposite: Bot
    counter_clockwise: Bot
    # weight is this lineup's share of the split's seeds, out of
    # WEIGHT_TOTAL. Shares stay whole-number weights, never percentages, so
    # no share is ever rounded.
    weight: int

    @property
    def seats(self) -> tuple[Bot, Bot, Bot]:
        """The three opponent bots, in seat order: clockwise, opposite, counter-clockwise."""

        return (self.clockwise, self.opposite, self.counter_clockwise)

    @property
    def name(self) -> str:
        """The short label, such as "v2|random|random", or "v2" for v2 in every seat."""

        return self.join_seats([bot.short_name for bot in self.seats])

    @property
    def opponent(self) -> str:
        """The text a run's manifest records as its opponent, to match runs by."""

        return self.join_seats([bot.spec for bot in self.seats])

    def join_seats(self, texts: list[str]) -> str:
        """Join one text per seat the way Go records a lineup.

        Go's Lineup.String (mlenv/lineup.go) has two cases:
        - all three seats hold the same bot: that bot's text once, which
          already means "this bot in every seat". V2 three times is "v2";
        - otherwise: the three texts joined by "|", in seat order. V2 then
          RANDOM twice is "v2|random|random".
        name and opponent both use this one rule, so they can never
        disagree about a lineup.
        """

        if self.clockwise == self.opposite == self.counter_clockwise:
            return texts[0]
        return LINEUP_SEPARATOR.join(texts)


# GAME_MIX is the six opponent lineups the dataset is made from, each with its
# planned share of the split's seeds. Each lineup has exactly one run
# directory. The strong bot is moved through all three seats in the middle
# three lineups, so the model never learns that one seat is the dangerous one.
GAME_MIX = (
    Lineup(clockwise=V2, opposite=V2, counter_clockwise=V2, weight=3),
    Lineup(clockwise=V2, opposite=RANDOM, counter_clockwise=RANDOM, weight=4),
    Lineup(clockwise=RANDOM, opposite=V2, counter_clockwise=RANDOM, weight=4),
    Lineup(clockwise=RANDOM, opposite=RANDOM, counter_clockwise=V2, weight=4),
    Lineup(clockwise=V2_EPSILON, opposite=V2_EPSILON, counter_clockwise=V2_EPSILON, weight=9),
    Lineup(clockwise=RANDOM, opposite=RANDOM, counter_clockwise=RANDOM, weight=6),
)

# WEIGHT_TOTAL is what the game mix's weights add up to: 30.
WEIGHT_TOTAL = sum(lineup.weight for lineup in GAME_MIX)

# SEAT_COUNT is the number of seats in every dataset game. opponentcheck plays
# each seed once from every seat, numbered 0 to SEAT_COUNT - 1, so each seed
# must have one game record per seat.
SEAT_COUNT = 4

# CURRENT_COUNTING maps each check-report.json field that says how the tokens
# were counted to the value the code uses now. A report counted any other way
# (an older tokenizer, a changed training sequence, another length limit) is
# out of date: its token counts no longer match what training would see.
CURRENT_COUNTING = {
    "tokenizer_repo": TOKENIZER_REPO,
    "tokenizer_revision": TOKENIZER_REVISION,
    "prompt_version": PROMPT_VERSION,
    "token_limit": TOKEN_LIMIT,
}

# INCOMPLETE_MESSAGE is the one failure in the report mark_split_incomplete
# writes: the split check was started but has not finished.
INCOMPLETE_MESSAGE = (
    "the split check did not finish: make sft-check stopped before the runs were checked "
    "together (RUNS matched no run, or a dataset check failed or was stopped). "
    "Fix that, then run make sft-check again."
)

# HASH_CHUNK_BYTES is how much of examples.jsonl file_sha256 reads at a time:
# 1 MiB, so a large file is never held in memory whole.
HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class RunDirectory:
    """One run directory given on the command line, as read by read_runs."""

    # path is the run directory as given on the command line. Every failure
    # about this run starts with it, so the report says which run to fix.
    path: Path
    # inputs is the run's manifest and game records, read by the dataset
    # check's read_inputs.
    inputs: RunInputs
    # seed_range is the run's own seeds, [seed_start, seed_start + seeds), or
    # None if its manifest is wrong. The checks across runs then leave this
    # run out: a wrong manifest has no range to compare.
    seed_range: SeedRange | None


class RunTotals(NamedTuple):
    """One run's totals, copied from its check-report.json once it is accepted."""

    # examples is how many examples the run's examples.jsonl holds.
    examples: int
    # tokens is the sum of every example's training-sequence length, end
    # token included: the report's tokens_total.
    tokens: int


def check_split(run_dirs: list[Path], split: str, out_dir: Path, config_path: Path) -> bool:
    """Check every run directory of one split together; return whether all passed.

    Writes split-report.json and split-report.md into out_dir, whether the
    check passed or failed, so the reasons can be read later.

    Raises CannotStart, and writes no report, if the runs or the config
    cannot be read.
    """

    failures = Failures()

    # Read every run and check its manifest on its own. Any unreadable run
    # stops the check before a report exists.
    runs = read_runs(run_dirs, split, config_path, failures)

    # Match each run to its game-mix lineup: exactly one run per lineup.
    runs_by_lineup = check_lineups(runs, failures)

    # No two runs may share a seed. (read_runs has already checked that each
    # run's seeds lie inside the split.)
    check_seed_overlaps(runs, failures)

    # Every seed in each run's range was played to the end from every seat.
    check_complete_games(runs, failures)

    # Take each run's example and token totals from its check-report.json,
    # but only from a report that still describes the run as it is now.
    run_totals = check_reports(runs, split, failures)

    # Put each lineup's planned share of seeds next to its actual share of
    # examples and of tokens. None when a lineup has no accepted run: the
    # failures above already say why.
    shares = work_out_shares(runs_by_lineup, run_totals)

    # Gather everything above into the report, then write it, even when a
    # check failed: the failures in it say what to fix.
    report = build_split_report(split, runs_by_lineup, shares, failures)
    write_split_report(out_dir, report)
    return report.passed


def read_runs(run_dirs: list[Path], split: str, config_path: Path, failures: Failures) -> list[RunDirectory]:
    """Read each run directory and check its manifest on its own.

    This uses the dataset check's own functions, so a run is read and its
    manifest judged exactly as check_sft_dataset.py does:
    - read_inputs reads the manifest and games.jsonl, and confirms
      examples.jsonl exists;
    - check_manifest checks the manifest's fields, that the run's seeds lie
      inside the split, and the board format, and returns the run's range.

    Raises CannotStart if any run cannot be read: one missing run means the
    split cannot be checked as a whole.

    Every problem check_manifest finds is added to failures with the run's
    directory in front. For example:
        runs/o2/train/random: run's seeds [990000, 1000010) are not all
        inside the train split [0, 1000000)
    """

    runs: list[RunDirectory] = []
    for run_dir in run_dirs:
        try:
            inputs = read_inputs(run_dir, split, config_path)
        except CannotStart as error:
            raise CannotStart(f"{run_dir}: {error}") from error

        # check_manifest records its problems without saying which run they
        # are about, because the dataset check only ever has one. Collect
        # them separately, then add each to the split's failures with the
        # directory in front.
        run_failures = Failures()
        seed_range = check_manifest(inputs, run_failures)
        for message in run_failures.stored:
            failures.add(f"{run_dir}: {message}")

        runs.append(RunDirectory(path=run_dir, inputs=inputs, seed_range=seed_range))
    return runs


def check_lineups(runs: list[RunDirectory], failures: Failures) -> dict[str, RunDirectory]:
    """Match each run to its game-mix lineup; there must be one run per lineup.

    A run's lineup is its manifest's opponent. Three problems are possible,
    each recorded as one failure:
        runs/o2/train/x: opponent 'heuristic-v1:...' is not a lineup of the game mix
        lineup random|v2|random has 2 run directories: runs/o2/train/a, runs/o2/train/b
        lineup v2-epsilon has no run directory
    The same directory given twice on the command line shows up as a lineup
    with 2 run directories, so it needs no check of its own.

    Returns each lineup's name mapped to its run, for the lineups that have
    exactly one run, in GAME_MIX order. The share table is built from it.
    """

    # Group the runs by opponent, keeping command-line order within a group.
    runs_by_opponent: dict[str, list[RunDirectory]] = {}
    known_opponents = {lineup.opponent for lineup in GAME_MIX}
    for run in runs:
        opponent = run.inputs.manifest.get("opponent")
        # check_manifest has already reported an opponent that is missing or
        # not text; reporting it again here would only repeat that.
        if not isinstance(opponent, str):
            continue
        if opponent not in known_opponents:
            failures.add(f"{run.path}: opponent {opponent!r} is not a lineup of the game mix")
            continue
        runs_by_opponent.setdefault(opponent, []).append(run)

    # Go through the lineups in GAME_MIX order, so the failures and the
    # returned runs come out in the same order every time.
    runs_by_lineup: dict[str, RunDirectory] = {}
    for lineup in GAME_MIX:
        matched = runs_by_opponent.get(lineup.opponent, [])
        if not matched:
            failures.add(f"lineup {lineup.name} has no run directory")
        elif len(matched) > 1:
            paths = ", ".join(str(run.path) for run in matched)
            failures.add(f"lineup {lineup.name} has {len(matched)} run directories: {paths}")
        else:
            runs_by_lineup[lineup.name] = matched[0]
    return runs_by_lineup


def check_seed_overlaps(runs: list[RunDirectory], failures: Failures) -> None:
    """Check that no two runs share a seed.

    Each seed is one map. If two runs both played it, that map's boards are
    in the dataset twice, under two lineups. Each run looks correct on its
    own, so only a check across runs can see this.

    Every pair of runs is compared, in command-line order, and each pair
    that shares seeds records one failure, naming the shared seeds:
        runs/o2/train/v2-r-r [10, 24) and runs/o2/train/r-v2-r [20, 33) share seeds [20, 24)

    Two kinds of run are skipped, because another function has already
    reported them and a second message would only repeat it:
    - a run with no seed range: its manifest is wrong, so read_runs could
      not work out its seeds;
    - the same directory given twice on the command line: it would "share"
      every seed with itself, and check_lineups has already reported it as
      a lineup with 2 run directories.
    """

    with_range = [run for run in runs if run.seed_range is not None]
    # Every pair, not only neighbours after sorting: a long range can contain
    # several shorter ones, and each of those pairs must be reported. With one
    # run per lineup there are only a handful of pairs.
    for index, first in enumerate(with_range):
        for second in with_range[index + 1 :]:
            if first.path == second.path:
                continue
            a, b = first.seed_range, second.seed_range
            # Two ranges share seeds when both are true:
            # - a starts before b ends, and
            # - b starts before a ends.
            # If either is false, one range ends before the other starts.
            # Examples, with a = [10, 24):
            # - b = [20, 33): 10 < 33 and 20 < 24, so they share 20 to 23;
            # - b = [30, 40): 30 < 24 is false, so b starts after a ends;
            # - b = [24, 37): 24 < 24 is false. They only touch: a range
            #   leaves out its end, so seed 24 is in b but not in a.
            if a.start < b.end and b.start < a.end:
                shared = SeedRange(max(a.start, b.start), min(a.end, b.end))
                failures.add(
                    f"{first.path} {format_range(a)} and {second.path} {format_range(b)} "
                    f"share seeds {format_range(shared)}"
                )


def check_complete_games(runs: list[RunDirectory], failures: Failures) -> None:
    """Check that every seed in each run's range has one completed game per seat.

    opponentcheck plays each seed once from every seat and writes one
    games.jsonl record per seat-game. Seeing all four seat numbers is not
    enough: opponentcheck writes failed games there too, so each record must
    also say "completed". Without this, a seed whose game crashed part-way
    would still count towards its lineup's share of seeds.

    Each problem records one failure, naming the run and the seed:
        runs/o2/train/v2 seed 12: seat 3 has no game record
        runs/o2/train/v2 seed 12: seat 1 has 2 game records
        runs/o2/train/v2 seed 12: seat 2's game is 'failed', not completed
    and, for records that are not a seat-game of this run:
        runs/o2/train/v2: 1 game record has no whole-number seed and seat
        runs/o2/train/v2: game record for seed 40, seat 0 is outside this run's seeds [0, 10) or seats 0 to 3

    A run with no seed range is skipped: its manifest is wrong, and
    read_runs has already reported it. A directory given twice on the
    command line is checked once, so its problems are not listed twice.
    """

    checked: set[Path] = set()
    for run in runs:
        if run.seed_range is None or run.path in checked:
            continue
        checked.add(run.path)
        seed_range = run.seed_range

        # Group the game records by (seed, seat). index_games is the dataset
        # check's own function, so both checks read the records the same way.
        # Each (seed, seat) holds a list, not one record: if a seat-game was
        # recorded twice, the list keeps both, and the loop below reports it.
        games_by_seat = index_games(run.inputs.games)

        # index_games skips any record without a whole-number seed and seat,
        # because it can't tell which seat-game the record belongs to. Count
        # the skipped records here, so they are reported, not lost. Example:
        # 10 records in the file, 9 in the lookup, so 1 was skipped.
        #
        # placed is how many records made it into the lookup. Each
        # (seed, seat) holds a list of records, usually just one, so add up
        # the lengths of all the lists. Example: three seat-games with 1, 1
        # and 2 records (one seat recorded twice) give 1 + 1 + 2 = 4.
        placed = sum(len(records) for records in games_by_seat.values())
        unplaced = len(run.inputs.games) - placed
        if unplaced:
            noun = "record has" if unplaced == 1 else "records have"
            failures.add(f"{run.path}: {unplaced} game {noun} no whole-number seed and seat")

        # A record for a seat-game this run never had means games.jsonl does
        # not belong with this manifest. Sorted, so the failures come out in
        # the same order every time.
        for key in sorted(games_by_seat):
            if key.seed not in range(seed_range.start, seed_range.end) or key.seat not in range(SEAT_COUNT):
                failures.add(
                    f"{run.path}: game record for seed {key.seed}, seat {key.seat} is outside "
                    f"this run's seeds {format_range(seed_range)} or seats 0 to {SEAT_COUNT - 1}"
                )

        # Every seat-game of the run: each seed in order, each seat in order.
        for seed in range(seed_range.start, seed_range.end):
            for seat in range(SEAT_COUNT):
                records = games_by_seat.get(SeatGame(seed, seat), [])
                where = f"{run.path} seed {seed}"
                if not records:
                    failures.add(f"{where}: seat {seat} has no game record")
                elif len(records) > 1:
                    failures.add(f"{where}: seat {seat} has {len(records)} game records")
                elif records[0].status != "completed":
                    failures.add(f"{where}: seat {seat}'s game is {records[0].status!r}, not completed")


def check_reports(runs: list[RunDirectory], split: str, failures: Failures) -> dict[Path, RunTotals]:
    """Accept each run's check-report.json only if it still describes the run.

    The split check never counts tokens itself: it reuses the totals the
    dataset check wrote. That is only safe if the report is about the same
    file, checked the same way, as the run holds now. So a report is
    accepted only if:
    - it exists and is a JSON object;
    - passed is true: the dataset check found no problem;
    - split is the split being checked;
    - it counted with today's tokenizer, training sequence and length limit
      (CURRENT_COUNTING);
    - its example count and SHA-256 equal the manifest's;
    - examples.jsonl as it is now still has the manifest's SHA-256, so the
      file was not replaced after it was checked;
    - manifest.json and games.jsonl are still the bytes the dataset check
      read: its verdict depended on them too (each example's lineup against
      the manifest's opponent, each turn against its game's finish_turn);
    - its tokens_total is possible for its example count and its longest
      example (see below).

    It never recounts quietly. A file that changed by accident must be
    looked at before it is used, so each rejected report records one
    failure, naming the run and every reason:
        runs/o2/train/v2: no check-report.json: run check_sft_dataset.py first
        runs/o2/train/v2: check-report.json records a failed check: fix the
        problems it lists, then run check_sft_dataset.py again
        runs/o2/train/v2: report is out of date: run check_sft_dataset.py
        again (tokenizer_revision is 'abc', expected 'da87...')

    Returns each accepted run's totals, keyed by its directory. A rejected
    run is left out, so its numbers never reach the share table.

    Skipped, like the other checks across runs: a run with no seed range
    (read_runs has already reported its manifest), and a directory given a
    second time on the command line.
    """

    totals: dict[Path, RunTotals] = {}
    checked: set[Path] = set()
    for run in runs:
        if run.seed_range is None or run.path in checked:
            continue
        checked.add(run.path)

        # Without a readable report there is nothing to compare, so stop
        # here for this run.
        report_path = run.path / REPORT_JSON_FILE
        if not report_path.is_file():
            failures.add(f"{run.path}: no {REPORT_JSON_FILE}: run check_sft_dataset.py first")
            continue
        try:
            report = read_json_object(report_path, REPORT_JSON_FILE)
        except ValueError as error:
            failures.add(f"{run.path}: {error}: run check_sft_dataset.py again")
            continue

        # A failed check gets its own message: rerunning the dataset check
        # will not help until the problems its report lists are fixed.
        if report.get("passed") is not True:
            failures.add(
                f"{run.path}: {REPORT_JSON_FILE} records a failed check: "
                "fix the problems it lists, then run check_sft_dataset.py again"
            )
            continue

        # Collect every reason the report is out of date, so one run of the
        # split check shows them all.
        reasons: list[str] = []
        if not same_value(report.get("split"), split):
            reasons.append(f"split is {report.get('split')!r}, expected {split!r}")
        for name, current in CURRENT_COUNTING.items():
            if not same_value(report.get(name), current):
                reasons.append(f"{name} is {report.get(name)!r}, expected {current!r}")

        # The report must describe the file the manifest describes. read_runs
        # has checked these two manifest fields exist with the right type:
        # the run has a seed range only if they do.
        manifest = run.inputs.manifest
        for name in ("examples", "examples_sha256"):
            if not same_value(report.get(name), manifest[name]):
                reasons.append(f"{name} is {report.get(name)!r}, but the manifest says {manifest[name]!r}")

        # The file on disk must still be the one the manifest describes. This
        # catches a file replaced after the check, when the manifest and the
        # report both still describe the old one.
        current_sha256 = file_sha256(run.path / EXAMPLES_FILE)
        if current_sha256 != manifest["examples_sha256"]:
            reasons.append(
                f"{EXAMPLES_FILE} SHA-256 is now {current_sha256}, "
                f"but the manifest says {manifest['examples_sha256']}"
            )

        # The manifest and the game records must still be the bytes the
        # dataset check judged. Example: with a manifest's opponent swapped
        # after the check, the run would be matched to another lineup, and
        # its tokens credited to it, while the examples it holds were checked
        # against the old opponent. run.inputs holds the hashes of the bytes
        # this split check read, so both checks are about the same files.
        for name, file_name, current in (
            ("manifest_sha256", MANIFEST_FILE, run.inputs.manifest_sha256),
            ("games_sha256", GAMES_FILE, run.inputs.games_sha256),
        ):
            if not same_value(report.get(name), current):
                reasons.append(
                    f"{file_name} SHA-256 is now {current}, but the report says {report.get(name)!r}"
                )

        # The token total must fit the report's own longest example L. Each
        # training sequence is at least 1 token (its end token alone) and at
        # most L, and L itself is at most TOKEN_LIMIT (the check passed). So
        # with N examples:
        # - the smallest total is one example of L tokens and N - 1 of 1
        #   token: L + N - 1;
        # - the largest is all N at L tokens: N * L.
        # Example: 8 examples with the longest at 1,605 tokens must total
        # 1,612 to 12,840. A total of 8 cannot be right, though it is at
        # least 1 token per example.
        tokens_total = report.get("tokens_total")
        examples = manifest["examples"]  # 0 or more: check_manifest rejects less
        if "tokens_longest" not in report:
            # Checked apart from its value: .get() would give None for a
            # missing key too, and None (null) is what an empty run's report
            # holds, so a missing key would pass as an empty run.
            reasons.append("tokens_longest is missing")
        elif not is_whole_number(tokens_total):
            reasons.append(f"tokens_total is {tokens_total!r}, not a whole number")
        elif examples == 0:
            # An empty run has no tokens, and no longest example (null).
            if tokens_total != 0 or report["tokens_longest"] is not None:
                reasons.append(
                    f"tokens_total is {tokens_total!r} and tokens_longest is "
                    f"{report['tokens_longest']!r}, but the run has no examples"
                )
        else:
            # !r, not :, for the longest: a value such as the text "100" then
            # shows its quotes, so it can't be mistaken for the number 100.
            longest = report["tokens_longest"]
            if not is_whole_number(longest) or not 1 <= longest <= TOKEN_LIMIT:
                reasons.append(f"tokens_longest is {longest!r}, not between 1 and {TOKEN_LIMIT:,}")
            else:
                lowest, highest = longest + examples - 1, examples * longest
                if not lowest <= tokens_total <= highest:
                    reasons.append(
                        f"tokens_total is {tokens_total:,}, but {examples:,} examples with the "
                        f"longest at {longest:,} tokens must have {lowest:,} to {highest:,}"
                    )

        if reasons:
            failures.add(
                f"{run.path}: report is out of date: run check_sft_dataset.py again ({'; '.join(reasons)})"
            )
            continue
        totals[run.path] = RunTotals(examples=manifest["examples"], tokens=tokens_total)
    return totals


def same_value(value: object, expected: object) -> bool:
    """Return whether a JSON value equals the expected value, type included.

    Plain == is too loose for JSON: Python treats true as equal to 1, and
    24576.0 as equal to 24576. A report holding either was not written by
    the dataset check, so it should not match.
    """

    return type(value) is type(expected) and value == expected


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file's exact bytes.

    The same fingerprint the dataset check records, read HASH_CHUNK_BYTES at
    a time. Example: a file holding the 3 bytes "abc" gives
    ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad.
    """

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def work_out_shares(
    runs_by_lineup: dict[str, RunDirectory], run_totals: dict[Path, RunTotals]
) -> list[LineupShare] | None:
    """Work out how much of the split each lineup makes up, planned and actual.

    Why: the plan shares out seeds, but the model learns from examples and
    their tokens, and one seed does not always give the same amount of
    either. A game against weak bots can end early and give fewer examples;
    a late-game board crowded with fleets is more tokens than an early one.
    This table shows how far the real mix moved from the plan. It never
    fails the check: it only reports.

    How, in two passes:
    1. Add up the examples and tokens of all six lineups: the split's totals.
    2. Divide each lineup's own numbers by those totals.

    A whole training split, with made-up numbers:

        lineup             weight  planned  examples  share   tokens      share
        v2                    3     10.0%       800   10.0%   1,800,000   15.0%
        v2|random|random      4     13.3%     1,040   13.0%   1,900,000   15.8%
        random|v2|random      4     13.3%       960   12.0%   1,700,000   14.2%
        random|random|v2      4     13.3%     1,000   12.5%   1,800,000   15.0%
        v2-epsilon            9     30.0%     2,600   32.5%   4,000,000   33.3%
        random                6     20.0%     1,600   20.0%     800,000    6.7%
        split total          30    100.0%     8,000  100.0%  12,000,000  100.0%

    Reading the last row: random got its planned 20% of the examples, but
    only 6.7% of the tokens. Its games end early, while boards are still
    short, so each example is fewer tokens. That is the kind of difference
    to look at before training.

    Returns one row per lineup, in GAME_MIX order, so the table always
    reads the same way. Returns None if any lineup has no accepted run (no
    run directory, or its report was rejected): a share of a split with a
    lineup missing would look right but be wrong. check_lineups and
    check_reports have already recorded why.
    """

    # First pass: find each lineup's totals. Stop at the first lineup that
    # has none, because without all six the split's totals are unknown.
    totals_by_lineup: dict[str, RunTotals] = {}
    for lineup in GAME_MIX:
        run = runs_by_lineup.get(lineup.name)
        if run is None or run.path not in run_totals:
            return None
        totals_by_lineup[lineup.name] = run_totals[run.path]

    # The split's totals: every lineup's examples, and every lineup's tokens.
    # In the example above, 800 + 1,040 + 960 + 1,000 + 2,600 + 1,600 = 8,000.
    split_examples = sum(totals.examples for totals in totals_by_lineup.values())
    split_tokens = sum(totals.tokens for totals in totals_by_lineup.values())

    # Second pass: each lineup's share of those totals.
    shares: list[LineupShare] = []
    for lineup in GAME_MIX:
        totals = totals_by_lineup[lineup.name]
        shares.append(
            LineupShare(
                name=lineup.name,
                weight=lineup.weight,
                examples=totals.examples,
                tokens=totals.tokens,
                # The plan's share, from the whole-number weight: 4 / 30 for
                # v2|random|random. Only divided here, never stored rounded.
                planned_seed_share=lineup.weight / WEIGHT_TOTAL,
                # 1,040 / 8,000 = 0.13 in the example. A split with no
                # examples at all has no shares, so None instead of a
                # division by zero.
                example_share=totals.examples / split_examples if split_examples else None,
                token_share=totals.tokens / split_tokens if split_tokens else None,
            )
        )
    return shares


def recorded_examples_sha256(run: RunDirectory) -> str | None:
    """The examples.jsonl SHA-256 to record for this run in the split report.

    It is the manifest's examples_sha256. When the split passes, check_reports
    has confirmed that the file on disk and the run's check-report.json both
    have this same value, so it names exactly the examples that were checked.
    A manifest without a text value gives None; read_runs has then reported
    the manifest as a failure, so the split doesn't pass.
    """

    value = run.inputs.manifest.get("examples_sha256")
    return value if isinstance(value, str) else None


def build_split_report(
    split: str,
    runs_by_lineup: dict[str, RunDirectory],
    shares: list[LineupShare] | None,
    failures: Failures,
) -> SplitReport:
    """Gather what the split check found into one SplitReport.

    The report module takes plain values only, so this is where the runs are
    turned into (lineup name, directory as text, examples SHA-256) records.
    Example: the run matched to v2|random|random becomes
        LineupRun(name="v2|random|random", directory="runs/o2/train/v2-r-r",
                  examples_sha256="3f2a...")

    The split passes only if no check recorded a failure. The share table
    never fails it: shares only report.
    """

    return SplitReport(
        passed=failures.count == 0,
        split=split,
        # How tokens had to be counted: the values check_reports compared
        # every check-report.json with.
        tokenizer_repo=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
        prompt_version=PROMPT_VERSION,
        token_limit=TOKEN_LIMIT,
        # runs_by_lineup is already in game-mix order (check_lineups builds
        # it that way), so the report lists the runs in that order too.
        runs=[
            LineupRun(name=name, directory=str(run.path), examples_sha256=recorded_examples_sha256(run))
            for name, run in runs_by_lineup.items()
        ],
        # The split's totals are the rows added up: 800 + 1,040 + ... in the
        # work_out_shares example. None when there are no rows to add.
        split_examples=None if shares is None else sum(row.examples for row in shares),
        split_tokens=None if shares is None else sum(row.tokens for row in shares),
        shares=shares,
        failure_count=failures.count,
        failures=list(failures.stored),
    )


def mark_split_incomplete(split: str, out_dir: Path) -> SplitReport:
    """Replace the split report with one that says the check has not finished.

    make sft-check calls this (through --mark-incomplete) before it checks
    any run, and before it checks that RUNS matched any run. Without it, a
    rerun that stops early, because RUNS matched nothing (the run folders
    were moved), a dataset check failed, or someone pressed Ctrl-C, would
    leave the previous run's report in place, and it could still say PASSED. With it, the report says
    PASSED only if the latest run got all the way to the split check, which
    then replaces this one with the real result.

    For example, a passing train split rerun after one run's examples were
    damaged: the dataset check fails on that run, make stops, and
    split-report.md now reads "FAILED" with INCOMPLETE_MESSAGE.
    """

    report = SplitReport(
        passed=False,
        split=split,
        tokenizer_repo=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
        prompt_version=PROMPT_VERSION,
        token_limit=TOKEN_LIMIT,
        runs=[],
        split_examples=None,
        split_tokens=None,
        shares=None,
        failure_count=1,
        failures=[INCOMPLETE_MESSAGE],
    )
    write_split_report(out_dir, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="*",
        help="every dataset run directory of the split, one per game-mix lineup",
    )
    parser.add_argument(
        "--mark-incomplete",
        action="store_true",
        help="only replace the split report with one saying the check has not finished; check nothing",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=SPLITS,
        help="the split the runs belong to",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="the directory to write split-report.json and split-report.md into",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="the run config that defines the split seed ranges (default: %(default)s)",
    )
    arguments = parser.parse_args(argv)

    if arguments.mark_incomplete:
        mark_split_incomplete(arguments.split, arguments.out)
        return 0
    # Run directories are optional only with --mark-incomplete.
    if not arguments.run_dirs:
        parser.error("give every run directory of the split")

    try:
        passed = check_split(arguments.run_dirs, arguments.split, arguments.out, arguments.config)
    except CannotStart as error:
        # No report was written: there was nothing to check.
        print(f"check_sft_split: cannot start: {error}", file=sys.stderr)
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
