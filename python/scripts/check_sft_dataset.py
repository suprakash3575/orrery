"""Check one O2 dataset run and write its check report.

A dataset run is one directory written by `opponentcheck -dataset`: the
examples (examples.jsonl), the game records (games.jsonl) and the manifest
(manifest.json) that describes how they were made. This check:

- confirms every example's seed belongs to the requested split and to the
  run's own seed range, so no validation board leaks into training data;
- confirms the examples file is the one the manifest describes;
- builds each example's full training sequence and counts its tokens with
  the pinned tokenizer, failing any that are too long for the model;
- writes check-report.json and check-report.md into the run directory,
  even when a check fails, so the reasons can be read later.

It never changes or removes an example. Run it from the python/ directory, as
a module like the other scripts, with the `llm` dependency group:

    uv run --group llm python -m scripts.check_sft_dataset <run-dir> --split train
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple, Sequence

from orrery.config import SeedRange, load_run_config
from orrery.jsonio import read_json_object
from orrery.paths import REPOSITORY_ROOT

# DEFAULT_CONFIG is the run config whose training_seeds and validation_seeds
# define the splits. The seed ranges are always read from it, never typed in.
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "rl-v2-4p.toml"

# SPLITS are the --split values, each naming a seed range in the config.
SPLITS = ("train", "validation")

# BOARD_FORMAT is the board text version this check understands. It must equal
# Go's textplay.BoardFormat; a new format needs this check reviewed too.
BOARD_FORMAT = "board-text-v1"

# The files opponentcheck -dataset writes into a run directory.
MANIFEST_FILE = "manifest.json"
GAMES_FILE = "games.jsonl"
EXAMPLES_FILE = "examples.jsonl"

# MAX_STORED_FAILURES caps how many problems the report lists one by one. A
# badly broken file could otherwise produce one line per example; the report
# still gives the full count.
MAX_STORED_FAILURES = 100


class CannotStart(Exception):
    """Raised when the check has nothing to report on.

    For example, the manifest is missing or is not valid JSON. The check then
    writes no report: main() prints the reason and exits with status 1.
    """


@dataclass
class Failures:
    """Every problem the check finds, collected by all the stages.

    The stages keep going after a problem, so one run lists as many problems
    as it can instead of stopping at the first.
    """

    # count is the number of problems found, including those not stored.
    count: int = 0
    # stored holds the first MAX_STORED_FAILURES problem descriptions, in the
    # order found. Each names what it is about, such as the example's seed,
    # seat and turn.
    stored: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        """Record one problem."""

        self.count += 1
        if len(self.stored) < MAX_STORED_FAILURES:
            self.stored.append(message)


@dataclass(frozen=True)
class RunInputs:
    """Everything the check reads before it looks at the examples."""

    # manifest is manifest.json as written by opponentcheck.
    manifest: dict[str, Any]
    # games holds the records of games.jsonl, one per seat-game, in file order.
    games: list[dict[str, Any]]
    # split_range is the requested split's seed range, from the run config.
    split_range: SeedRange


class SeatGame(NamedTuple):
    """One game seen from one seat: the key for looking up its record."""

    # seed is the map's scenario seed: the same seed always makes the same map.
    seed: int
    # seat is the tested bot's seat, 0 to 3. Each seed is played once from
    # every seat, so one seed gives four seat-games.
    seat: int


@dataclass(frozen=True)
class GameRecord:
    """The parts of one games.jsonl record this check uses."""

    # status is "completed" for a game that finished, and another word, such
    # as "failed", otherwise. None if the record has no text status.
    status: str | None
    # finish_turn is the turn number after the game's last turn: the game's
    # first turn is 0, so its last is finish_turn - 1. None if the record has
    # no whole-number value for it; stage 4 reports that.
    finish_turn: int | None


# GamesBySeat maps each seat-game to every record found for it. A correct run
# has exactly one record per key; stage 4 reports any other number.
GamesBySeat = dict[SeatGame, list[GameRecord]]


@dataclass
class ExampleStats:
    """What one pass over examples.jsonl measured."""

    # lines is how many lines the file has; each line is one example.
    lines: int = 0
    # sha256 is the hex SHA-256 of the file's exact bytes, to compare with
    # the manifest's examples_sha256.
    sha256: str = ""
    # token_counts holds each example's training-sequence length in tokens,
    # end token included, in file order.
    token_counts: list[int] = field(default_factory=list)
    # holds is how many examples have the move "hold".
    holds: int = 0
    # by_third counts examples in the early, middle and late third of their
    # completed seat-game.
    by_third: list[int] = field(default_factory=lambda: [0, 0, 0])


def check_dataset(run_dir: Path, split: str, tokenizer: Any, config_path: Path) -> dict[str, Any]:
    """Check one dataset run, write its report, and return the report.

    The tokenizer is a parameter, not loaded here, so tests can pass a small
    stand-in instead of downloading the real one.

    Raises CannotStart, and writes no report, if the run's files or the
    config cannot be read.
    """

    failures = Failures()

    # Stage 1: read the manifest, the game records and the split's range.
    # Anything unreadable here stops the check before a report exists.
    inputs = read_inputs(run_dir, split, config_path)

    # Stage 2: check the manifest itself. It returns the run's own seed range,
    # or None if the manifest is wrong. Examples cannot be judged against a
    # wrong range, so stage 4 is then skipped.
    run_range = check_manifest(inputs, failures)

    # Stage 3: index the game records by (seed, seat), so each example can
    # find its game in one lookup.
    games_by_seat = index_games(inputs.games)

    # Stage 4: one pass over examples.jsonl. It hashes and counts the lines,
    # checks every example, and counts each one's tokens.
    stats = ExampleStats()
    if run_range is not None:
        stats = read_examples(run_dir, inputs, run_range, games_by_seat, tokenizer, failures)

    # Stage 5: the file read in stage 4 must be the one the manifest
    # describes: same number of lines, same SHA-256. Skipped with stage 4.
    if run_range is not None:
        compare_with_manifest(inputs.manifest, stats, failures)

    # Stage 6: build the report from everything above, then write it, even
    # when a check failed, so the reasons can be read later.
    report = build_report(split, inputs, stats, failures)
    write_report(run_dir, report)
    return report


def read_inputs(run_dir: Path, split: str, config_path: Path) -> RunInputs:
    """Stage 1: read the manifest, the game records and the split's range.

    This only asks "can it be read?". Whether the contents are right is for
    the later stages, whose problems go into the report.
    """

    # The split's seed range. The loader reads and validates the whole
    # config; any problem it finds means there is no trustworthy split.
    try:
        config = load_run_config(config_path)
    except (OSError, ValueError, TypeError) as error:
        raise CannotStart(f"run config {config_path} cannot be read: {error}") from error
    split_range = config.training_seeds if split == "train" else config.validation_seeds

    # The manifest. read_json_object already says whether the file is
    # missing, is not JSON, or is not a JSON object.
    try:
        manifest = read_json_object(run_dir / MANIFEST_FILE, MANIFEST_FILE)
    except ValueError as error:
        raise CannotStart(str(error)) from error

    games = read_game_records(run_dir / GAMES_FILE)

    # examples.jsonl is opened only in stage 4, but without it there is
    # nothing to check, so find that out now.
    if not (run_dir / EXAMPLES_FILE).is_file():
        raise CannotStart(f"{EXAMPLES_FILE} is missing: {run_dir / EXAMPLES_FILE}")

    return RunInputs(manifest=manifest, games=games, split_range=split_range)


def read_game_records(path: Path) -> list[dict[str, Any]]:
    """Read games.jsonl: one JSON object per line, one line per seat-game."""

    try:
        text = path.read_text()
    except OSError as error:
        raise CannotStart(f"{GAMES_FILE} cannot be read: {path}: {error}") from error

    records: list[dict[str, Any]] = []
    # Line numbers start at 1, as an editor shows them, so a message points
    # straight at the bad line.
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise CannotStart(f"{GAMES_FILE} line {number} is not valid JSON") from error
        if not isinstance(record, dict):
            raise CannotStart(f"{GAMES_FILE} line {number} is not a JSON object")
        records.append(record)
    return records


def check_manifest(inputs: RunInputs, failures: Failures) -> SeedRange | None:
    """Stage 2: check the manifest; return the run's seed range if it is valid.

    Returns None if anything is wrong. The later stages compare every example
    with the manifest's range, opponent and hash, so a wrong manifest would
    make all of those comparisons meaningless; they are skipped instead.
    """

    manifest = inputs.manifest
    problems_before = failures.count

    # The fields the later stages rely on, with the type each must have.
    for name in ("seed_start", "seeds", "examples"):
        if name not in manifest:
            failures.add(f"{MANIFEST_FILE}: {name} is missing")
        elif not is_whole_number(manifest[name]):
            failures.add(f"{MANIFEST_FILE}: {name} must be a whole number, not {manifest[name]!r}")
    for name in ("opponent", "examples_sha256", "board_format"):
        if name not in manifest:
            failures.add(f"{MANIFEST_FILE}: {name} is missing")
        elif not isinstance(manifest[name], str):
            failures.add(f"{MANIFEST_FILE}: {name} must be text, not {manifest[name]!r}")
    # If the loops above added any problem, a field is missing or has the
    # wrong type. Stop here: the checks below would read those fields and
    # crash on them (for example, seed_start + seeds with seeds missing).
    if failures.count > problems_before:
        return None

    # The run's seeds are [seed_start, seed_start + seeds): the start is
    # included and the end is not, like every seed range in the project.
    seed_start, seeds = manifest["seed_start"], manifest["seeds"]
    if seeds <= 0:
        failures.add(f"{MANIFEST_FILE}: seeds must be above 0, not {seeds}")
        return None
    run_range = SeedRange(seed_start, seed_start + seeds)

    # The whole range must lie inside the split. Checking only the examples
    # would miss a run whose range overlaps the other split but whose
    # sampled examples happen to avoid those seeds.
    split_range = inputs.split_range
    if run_range.start < split_range.start or run_range.end > split_range.end:
        failures.add(
            f"run's seeds {format_range(run_range)} are not all inside the "
            f"split {format_range(split_range)}"
        )

    if manifest["board_format"] != BOARD_FORMAT:
        failures.add(
            f"{MANIFEST_FILE}: board_format is {manifest['board_format']!r}, not {BOARD_FORMAT!r}"
        )

    return run_range if failures.count == problems_before else None


def is_whole_number(value: object) -> bool:
    """Return whether a JSON value is an integer.

    JSON true and false arrive as Python bools, which Python also counts as
    integers, so they are ruled out explicitly.
    """

    return isinstance(value, int) and not isinstance(value, bool)


def format_range(seed_range: SeedRange) -> str:
    """Write a seed range as [start, end), the way the project describes them."""

    return f"[{seed_range.start}, {seed_range.end})"


def index_games(games: list[dict[str, Any]]) -> GamesBySeat:
    """Stage 3: map each (seed, seat) to its game records.

    Each key holds a list, not one record: a correct run has exactly one
    record per seat-game, and a list lets stage 4 notice a second one instead
    of letting it silently replace the first.

    This stage judges nothing. A record without a whole-number seed and seat
    cannot be placed, so it is left out; an example that needed it then
    finds no record and fails in stage 4. The split check reads every record
    when it checks that the games are complete.
    """

    games_by_seat: GamesBySeat = {}
    for record in games:
        seed, seat = record.get("seed"), record.get("seat")
        if not (is_whole_number(seed) and is_whole_number(seat)):
            continue
        # Keep only the fields the check uses. A value of the wrong type
        # becomes None, so stage 4 can report it against the example.
        status = record.get("status")
        finish_turn = record.get("finish_turn")
        game = GameRecord(
            status=status if isinstance(status, str) else None,
            finish_turn=finish_turn if is_whole_number(finish_turn) else None,
        )
        games_by_seat.setdefault(SeatGame(seed, seat), []).append(game)
    return games_by_seat


def read_examples(
    run_dir: Path,
    inputs: RunInputs,
    run_range: SeedRange,
    games_by_seat: GamesBySeat,
    tokenizer: Any,
    failures: Failures,
) -> ExampleStats:
    """Stage 4: check every example and measure the file in one pass."""

    raise NotImplementedError("6.4 step 6")


def compare_with_manifest(manifest: dict[str, Any], stats: ExampleStats, failures: Failures) -> None:
    """Stage 5: the examples file must match the manifest's count and hash."""

    raise NotImplementedError("6.4 step 7")


def build_report(split: str, inputs: RunInputs, stats: ExampleStats, failures: Failures) -> dict[str, Any]:
    """Stage 6a: put the report together."""

    raise NotImplementedError("6.4 step 8")


def write_report(run_dir: Path, report: dict[str, Any]) -> None:
    """Stage 6b: write check-report.json and check-report.md."""

    raise NotImplementedError("6.4 step 9")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="the dataset run directory to check")
    parser.add_argument(
        "--split",
        required=True,
        choices=SPLITS,
        help="the split this run's seeds must belong to",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="the run config that defines the split seed ranges (default: %(default)s)",
    )
    arguments = parser.parse_args(argv)

    # Imported here so that importing this script (as the tests do) never
    # needs transformers; only a real run loads the real tokenizer.
    from orrery.llm.tokenizer import load_tokenizer

    try:
        report = check_dataset(arguments.run_dir, arguments.split, load_tokenizer(), arguments.config)
    except CannotStart as error:
        # No report was written: there was nothing to check.
        print(f"check_sft_dataset: cannot start: {error}", file=sys.stderr)
        return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
