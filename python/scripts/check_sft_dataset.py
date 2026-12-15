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
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from orrery.config import SeedRange, load_run_config
from orrery.jsonio import write_text_atomic
from orrery.llm.sequence import PROMPT_VERSION, build_training_sequence
from orrery.llm.tokenizer import TOKEN_LIMIT, TOKENIZER_REPO, TOKENIZER_REVISION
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

# The files this check writes into the same run directory.
REPORT_JSON_FILE = "check-report.json"
REPORT_MARKDOWN_FILE = "check-report.md"

# MARKDOWN_FAILURES_SHOWN is how many problems a Markdown report lists one by
# one. The JSON report lists every problem, so each one can be traced to its
# example; the Markdown page, read by a person, shows only the first ones. A
# badly broken file can have one problem per example.
MARKDOWN_FAILURES_SHOWN = 100


class CannotStart(Exception):
    """Raised when the check has nothing to report on.

    For example, the manifest is missing or is not valid JSON. The check then
    writes no report: main() prints the reason and exits with status 1.
    """


@dataclass
class Failures:
    """Every problem the check finds, collected by all its functions.

    The check keeps going after a problem, so one run lists as many problems
    as it can instead of stopping at the first.
    """

    # count is the number of problems found: always len(stored).
    count: int = 0
    # stored holds every problem description, in the order found. Each names
    # what it is about, such as the example's seed, seat and turn, so that
    # even the 101st problem can be traced to its example.
    stored: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        """Record one problem."""

        self.count += 1
        self.stored.append(message)


@dataclass(frozen=True)
class RunInputs:
    """Everything the check reads before it looks at the examples."""

    # manifest is manifest.json as written by opponentcheck.
    manifest: dict[str, Any]
    # games holds the records of games.jsonl, one per seat-game, in file order.
    games: list[dict[str, Any]]
    # manifest_sha256 and games_sha256 are the hex SHA-256 of the exact bytes
    # of manifest.json and games.jsonl that manifest and games were parsed
    # from. The report records them, so the split check can tell later
    # whether either file changed after this check judged it.
    manifest_sha256: str
    games_sha256: str
    # split is the requested split's name, "train" or "validation".
    split: str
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
    # no whole-number value for it; find_game_record reports that.
    finish_turn: int | None


@dataclass(frozen=True)
class Example:
    """One line of examples.jsonl, once its fields are known to be usable."""

    # seed, seat and turn say where the example comes from: the map, the
    # tested bot's seat, and the turn number (the game's first turn is 0).
    seed: int
    seat: int
    turn: int
    # lineup is who the bot played against, in canonical form; it must equal
    # the manifest's opponent.
    lineup: str
    # format names the board text version; it must equal BOARD_FORMAT.
    format: str
    # board is the board as text, and move the bot's move as text, such as
    # "3>7 11" or "hold". Together they make the training sequence.
    board: str
    move: str

    def name(self) -> str:
        """Name the example in a failure message, e.g. "seed 15 (seat 2, turn 88)"."""

        return f"seed {self.seed} (seat {self.seat}, turn {self.turn})"


# GamesBySeat maps each seat-game to every record found for it. A correct run
# has exactly one record per key; find_game_record reports any other number.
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


@dataclass(frozen=True)
class CheckReport:
    """Everything check-report.json records, in the order it is written.

    The first group says what was checked. The split check compares those
    fields with the current code before it trusts this report's token counts.
    """

    # passed is True if the check found no problem at all.
    passed: bool
    # split is the split the seeds were checked against: "train" or
    # "validation".
    split: str
    # tokenizer_repo and tokenizer_revision name the pinned tokenizer that
    # counted the tokens (see build_report for why the pinned one).
    tokenizer_repo: str
    tokenizer_revision: str
    # prompt_version names how each training sequence was built.
    prompt_version: str
    # token_limit is the length limit the check applied: the longest training
    # sequence it accepts (TOKEN_LIMIT). Not the longest example; that is
    # tokens_longest.
    token_limit: int
    # examples and examples_sha256 are the line count and SHA-256 of
    # examples.jsonl as read from disk. They are 0 and "" if the file was
    # not read, because the manifest was wrong.
    examples: int
    examples_sha256: str
    # manifest_sha256 and games_sha256 are the SHA-256 of manifest.json and
    # games.jsonl as this check read them. The verdict depends on them too:
    # each example's lineup is compared with the manifest's opponent, and
    # its turn with its game's finish_turn. So the split check reuses this
    # report only while both files are still byte-for-byte the same.
    manifest_sha256: str
    games_sha256: str

    # The measurements, over every example that was tokenized. Token counts
    # are of the full training sequence, end token included.
    # examples_measured is how many examples were tokenized. It can be below
    # examples when some lines could not be read, and it is what hold_share
    # is a share of.
    examples_measured: int
    # tokens_total is the sum of all their token counts.
    tokens_total: int
    # tokens_median is a typical example's length, and tokens_p99 the length
    # 99% of examples are at or below (nearest-rank percentiles; see
    # nearest_rank). tokens_longest is the longest example's length, to
    # compare with token_limit. All None when no example was measured.
    tokens_median: int | None
    tokens_p99: int | None
    tokens_longest: int | None
    # tokens_per_seed is tokens_total divided by the manifest's seeds: the
    # sampled tokens one seed gives over its four seats. None if the
    # manifest has no usable seeds.
    tokens_per_seed: float | None
    # hold_share is the share of measured examples whose move is "hold".
    hold_share: float | None
    # examples_by_third_of_completed_game counts examples in the early,
    # middle and late third of their own completed seat-game, so a short
    # game's thirds hold few turns.
    examples_by_third_of_completed_game: dict[str, int]

    # The problems. failure_count is how many were found, and failures lists
    # every one of them, in the order found.
    failure_count: int
    failures: list[str]


def check_dataset(run_dir: Path, split: str, tokenizer: Any, config_path: Path) -> CheckReport:
    """Check one dataset run, write its report, and return the report.

    The tokenizer is a parameter, not loaded here, so tests can pass a small
    stand-in instead of downloading the real one.

    Raises CannotStart, and writes no report, if the run's files or the
    config cannot be read.
    """

    failures = Failures()

    # Read the manifest, the game records and the split's range. Anything
    # unreadable here stops the check before a report exists.
    inputs = read_inputs(run_dir, split, config_path)

    # Check the manifest itself. It returns the run's own seed range, or None
    # if the manifest is wrong. Examples cannot be judged against a wrong
    # range, so read_examples is then skipped.
    run_range = check_manifest(inputs, failures)

    # Index the game records by (seed, seat), so each example can find its
    # game in one lookup.
    games_by_seat = index_games(inputs.games)

    # One pass over examples.jsonl. It hashes and counts the lines, checks
    # every example, and counts each one's tokens.
    stats = ExampleStats()
    if run_range is not None:
        stats = read_examples(run_dir, inputs, run_range, games_by_seat, tokenizer, failures)

    # The file just read must be the one the manifest describes: same number
    # of lines, same SHA-256. Skipped when read_examples was.
    if run_range is not None:
        compare_with_manifest(inputs.manifest, stats, failures)

    # Build the report from everything above, then write it, even when a
    # check failed, so the reasons can be read later.
    report = build_report(split, inputs, stats, failures)
    write_report(run_dir, report)
    return report


def read_inputs(run_dir: Path, split: str, config_path: Path) -> RunInputs:
    """Read the manifest, the game records and the split's range.

    This only asks "can it be read?". Whether the contents are right is for
    the later checks, whose problems go into the report.
    """

    # The split's seed range. The loader reads and validates the whole
    # config; any problem it finds means there is no trustworthy split.
    try:
        config = load_run_config(config_path)
    except (OSError, ValueError, TypeError) as error:
        raise CannotStart(f"run config {config_path} cannot be read: {error}") from error
    split_range = config.training_seeds if split == "train" else config.validation_seeds

    manifest, manifest_sha256 = read_manifest(run_dir / MANIFEST_FILE)
    games, games_sha256 = read_game_records(run_dir / GAMES_FILE)

    # examples.jsonl is opened only by read_examples, but without it there is
    # nothing to check, so find that out now.
    if not (run_dir / EXAMPLES_FILE).is_file():
        raise CannotStart(f"{EXAMPLES_FILE} is missing: {run_dir / EXAMPLES_FILE}")

    return RunInputs(
        manifest=manifest,
        games=games,
        manifest_sha256=manifest_sha256,
        games_sha256=games_sha256,
        split=split,
        split_range=split_range,
    )


def read_manifest(path: Path) -> tuple[dict[str, Any], str]:
    """Read manifest.json; return it and the SHA-256 of its bytes.

    The file is read once, and both the hash and the parsed manifest come
    from those same bytes. Reading it twice (once to hash, once to parse)
    could hash one version of the file and check another, if it changed in
    between.
    """

    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise CannotStart(f"{MANIFEST_FILE} is missing: {path}") from error
    except OSError as error:
        raise CannotStart(f"{MANIFEST_FILE} cannot be read: {path}: {error}") from error
    try:
        manifest = json.loads(data)
    # ValueError, not only JSONDecodeError: Python also raises a plain
    # ValueError for a whole number longer than its digit limit (4,300
    # digits by default). JSONDecodeError and UnicodeDecodeError are both
    # kinds of ValueError, so this one catch covers all three.
    except ValueError as error:
        raise CannotStart(f"{MANIFEST_FILE} is invalid JSON: {path}") from error
    if not isinstance(manifest, dict):
        raise CannotStart(f"{MANIFEST_FILE} must be a JSON object")
    return manifest, hashlib.sha256(data).hexdigest()


def read_game_records(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read games.jsonl: one JSON object per line, one line per seat-game.

    Returns the records and the SHA-256 of the file's bytes, both from one
    read of the file, as read_manifest does.
    """

    try:
        data = path.read_bytes()
        text = data.decode()
    except OSError as error:
        raise CannotStart(f"{GAMES_FILE} cannot be read: {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise CannotStart(f"{GAMES_FILE} is not UTF-8 text: {path}") from error

    records: list[dict[str, Any]] = []
    # Line numbers start at 1, as an editor shows them, so a message points
    # straight at the bad line.
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            record = json.loads(line)
        # ValueError also covers a whole number over Python's digit limit
        # (see read_manifest).
        except ValueError as error:
            raise CannotStart(f"{GAMES_FILE} line {number} is not valid JSON") from error
        if not isinstance(record, dict):
            raise CannotStart(f"{GAMES_FILE} line {number} is not a JSON object")
        records.append(record)
    return records, hashlib.sha256(data).hexdigest()


def check_manifest(inputs: RunInputs, failures: Failures) -> SeedRange | None:
    """Check the manifest; return the run's seed range if it is valid.

    Returns None if anything is wrong. The later checks compare every example
    with the manifest's range, opponent and hash, so a wrong manifest would
    make all of those comparisons meaningless; they are skipped instead.
    """

    manifest = inputs.manifest
    problems_before = failures.count

    # The fields the later checks rely on, with the type each must have.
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
    # A run can have no examples (no game had a turn with anything to
    # decide, so there was nothing to save), but never fewer than none.
    # Rejected here, so every later check can rely on examples >= 0 (the
    # token bounds in the split check do).
    if manifest["examples"] < 0:
        failures.add(f"{MANIFEST_FILE}: examples must be 0 or more, not {manifest['examples']}")
        return None
    run_range = SeedRange(seed_start, seed_start + seeds)

    # The whole range must lie inside the split. Checking only the examples
    # would miss a run whose range overlaps the other split but whose
    # sampled examples happen to avoid those seeds.
    split_range = inputs.split_range
    if run_range.start < split_range.start or run_range.end > split_range.end:
        failures.add(
            f"run's seeds {format_range(run_range)} are not all inside the "
            f"{inputs.split} split {format_range(split_range)}"
        )

    if manifest["board_format"] != BOARD_FORMAT:
        failures.add(f"{MANIFEST_FILE}: board_format is {manifest['board_format']!r}, not {BOARD_FORMAT!r}")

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
    """Map each (seed, seat) to its game records.

    Each key holds a list, not one record: a correct run has exactly one
    record per seat-game, and a list lets find_game_record notice a second
    one instead of letting it silently replace the first.

    This function judges nothing. A record without a whole-number seed and
    seat cannot be placed, so it is left out; an example that needed it then
    finds no record and fails in find_game_record. The split check reads every record
    when it checks that the games are complete.
    """

    games_by_seat: GamesBySeat = {}
    for record in games:
        seed, seat = record.get("seed"), record.get("seat")
        if not (is_whole_number(seed) and is_whole_number(seat)):
            continue
        # Keep only the fields the check uses. A value of the wrong type
        # becomes None, so find_game_record can report it against the example.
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
    """Go through examples.jsonl once, checking and measuring.

    For every line of the file it does three things:
    1. Adds the line to the file's fingerprint (SHA-256) and line count, so
       compare_with_manifest can confirm this is the file the manifest
       describes.
    2. Reads the line as an example (parse_example) and checks it
       (check_example). Problems go into failures.
    3. Adds the example's numbers to the returned stats: its token count,
       whether it is a hold, and which third of its game it is from.

    The file is read one line at a time, never whole, so even a large run
    needs little memory. Lines are read as raw bytes, newline included,
    because the fingerprint must cover the file's exact bytes.

    Returns the stats for the whole file.
    """

    stats = ExampleStats()
    digest = hashlib.sha256()
    with (run_dir / EXAMPLES_FILE).open("rb") as source:
        # Line numbers start at 1, as an editor shows them.
        for number, raw in enumerate(source, start=1):
            digest.update(raw)
            stats.lines += 1
            example = parse_example(raw, number, failures)
            # A line that cannot be read as an example has nothing reliable
            # left to check; move on to the next line.
            if example is not None:
                check_example(example, inputs, run_range, games_by_seat, tokenizer, failures, stats)
    stats.sha256 = digest.hexdigest()
    return stats


def parse_example(raw: bytes, number: int, failures: Failures) -> Example | None:
    """Turn one line of examples.jsonl into an Example.

    raw is the line's bytes, and number its line number (the first line is 1).

    Returns the Example if the line is a JSON object with every field present
    and of the right type: seed, seat and turn whole numbers; lineup, format,
    board and move text. Otherwise it records one failure for the line and
    returns None, and the line is not checked further.

    Example: the line {"seed": 3} records
        examples.jsonl line 4: seat is missing; turn is missing; ...
    Such problems are named by line number, not by seed, seat and turn,
    because those may be the very fields that are missing.
    """

    try:
        value = json.loads(raw)
    except ValueError:
        # ValueError covers both bad JSON and bytes that are not UTF-8 text.
        failures.add(f"{EXAMPLES_FILE} line {number} is not valid JSON")
        return None
    if not isinstance(value, dict):
        failures.add(f"{EXAMPLES_FILE} line {number} is not a JSON object")
        return None

    problems: list[str] = []
    for name in ("seed", "seat", "turn"):
        if name not in value:
            problems.append(f"{name} is missing")
        elif not is_whole_number(value[name]):
            problems.append(f"{name} must be a whole number, not {value[name]!r}")
    for name in ("lineup", "format", "board", "move"):
        if name not in value:
            problems.append(f"{name} is missing")
        elif not isinstance(value[name], str):
            problems.append(f"{name} must be text, not {value[name]!r}")
    if problems:
        failures.add(f"{EXAMPLES_FILE} line {number}: " + "; ".join(problems))
        return None

    return Example(
        seed=value["seed"],
        seat=value["seat"],
        turn=value["turn"],
        lineup=value["lineup"],
        format=value["format"],
        board=value["board"],
        move=value["move"],
    )


def check_example(
    example: Example,
    inputs: RunInputs,
    run_range: SeedRange,
    games_by_seat: GamesBySeat,
    tokenizer: Any,
    failures: Failures,
    stats: ExampleStats,
) -> None:
    """Check one example, then add its numbers to stats.

    The checks, each recording a failure named after the example, such as
    "seed 15 (seat 2, turn 88) is outside this run's range [0, 10)":
    - its board format is BOARD_FORMAT;
    - its seed is inside the split, and inside this run's own seed range;
    - its lineup equals the manifest's opponent;
    - it came from exactly one completed game, during that game
      (find_game_record);
    - its full training sequence is at most TOKEN_LIMIT tokens.

    Checks that do not depend on each other all run, so one run of the check
    lists every problem. A check that would be meaningless after an earlier
    failure is skipped; the comments below say where.

    Then it adds to stats: the token count, whether the move is a hold, and
    which third of its game the turn falls in.
    """

    name = example.name()

    if example.format != BOARD_FORMAT:
        failures.add(f"{name}: format is {example.format!r}, not {BOARD_FORMAT!r}")

    # The leak check. check_manifest confirmed the run's range lies inside the
    # split, so a seed outside the split is outside the run's range too. Only
    # the split message is given then: a seed from the other split is a leak,
    # the more serious of the two problems.
    split_range = inputs.split_range
    in_run = run_range.start <= example.seed < run_range.end
    if not split_range.start <= example.seed < split_range.end:
        failures.add(f"{name} is outside the {inputs.split} split {format_range(split_range)}")
    elif not in_run:
        failures.add(f"{name} is outside this run's range {format_range(run_range)}")

    # Both strings come from the same canonical lineup in Go, so any
    # difference means the example belongs to another run.
    if example.lineup != inputs.manifest["opponent"]:
        failures.add(
            f"{name}: lineup {example.lineup!r} differs from the manifest's "
            f"opponent {inputs.manifest['opponent']!r}"
        )

    # Skipped for a seed outside the run: the run never played it, so it has
    # no game record, and looking would only report the same problem again.
    finish_turn = find_game_record(example, games_by_seat, failures) if in_run else None

    # The length check runs even if a check above failed, so an example that
    # is too long is always reported, whatever else is wrong with it.
    sequence = build_training_sequence(tokenizer, example.board, example.move)
    tokens = len(sequence.input_ids)
    if tokens > TOKEN_LIMIT:
        failures.add(f"{name} is {tokens:,} tokens, over the {TOKEN_LIMIT:,} limit")

    stats.token_counts.append(tokens)
    if example.move == "hold":
        stats.holds += 1
    # The third of its game: 0 early, 1 middle, 2 late. For example, in a
    # game whose finish_turn is 30, turn 10 is (3 * 10) // 30 = 1, middle.
    # Skipped when find_game_record found no usable game: no finish_turn.
    if finish_turn is not None:
        stats.by_third[(3 * example.turn) // finish_turn] += 1


def find_game_record(example: Example, games_by_seat: GamesBySeat, failures: Failures) -> int | None:
    """Find the game the example came from, and return that game's finish_turn.

    Every example is one turn of one seat-game, and games.jsonl has one
    record for each seat-game. This looks up the record for the example's
    (seed, seat) and checks that the example really belongs to it.

    Returns the game's finish_turn, used to place the example in a third of
    its game, only if all of these hold:
    - there is exactly one record for (seed, seat);
    - that game completed;
    - the record has a whole-number finish_turn;
    - the example's turn is one of the game's turns.
    Otherwise it records which one failed and returns None.

    Example: an example at turn 140 from a game with finish_turn 139 records
        seed 3 (seat 1, turn 140): turn 140 is not inside its game's turns [0, 139)
    """

    name = example.name()
    records = games_by_seat.get(SeatGame(example.seed, example.seat), [])
    if not records:
        failures.add(f"{name} has no game record")
        return None
    if len(records) > 1:
        failures.add(f"{name} has {len(records)} game records, not one")
        return None

    record = records[0]
    if record.status != "completed":
        failures.add(f"{name}: its game is {record.status!r}, not completed")
        return None
    if record.finish_turn is None:
        failures.add(f"{name}: its game record has no whole-number finish_turn")
        return None
    # An example's turn is numbered before that turn is played, and
    # finish_turn after the last one, so the game's turns are
    # [0, finish_turn): the last one is finish_turn - 1.
    if not 0 <= example.turn < record.finish_turn:
        failures.add(f"{name}: turn {example.turn} is not inside its game's turns [0, {record.finish_turn})")
        return None
    return record.finish_turn


def compare_with_manifest(manifest: dict[str, Any], stats: ExampleStats, failures: Failures) -> None:
    """Confirm examples.jsonl is the file the manifest describes.

    opponentcheck writes the manifest last, recording the finished file's
    number of lines (examples) and fingerprint (examples_sha256). If the file
    on disk gives different values, it was cut short, added to, or replaced
    after the run, and the manifest's settings no longer describe it.

    Example: a file with one line removed records
        examples.jsonl has 799 lines, but the manifest says 800

    Only called after check_manifest passed, so both manifest fields exist
    and have the right type.
    """

    if stats.lines != manifest["examples"]:
        failures.add(f"{EXAMPLES_FILE} has {stats.lines} lines, but the manifest says {manifest['examples']}")
    if stats.sha256 != manifest["examples_sha256"]:
        failures.add(
            f"{EXAMPLES_FILE} SHA-256 is {stats.sha256}, but the manifest says {manifest['examples_sha256']}"
        )


def build_report(split: str, inputs: RunInputs, stats: ExampleStats, failures: Failures) -> CheckReport:
    """Put every result of the check into one CheckReport.

    This only gathers results; it checks nothing. CheckReport describes each
    field.

    The tokenizer fields name the pinned tokenizer, not the one passed to
    check_dataset: main() always passes the pinned one, and only tests pass
    a stand-in. A loaded tokenizer cannot report its revision, so the pinned
    constants are the only way to record it.

    Measurements that need at least one example are None when there are
    none, for example when check_manifest failed and no example was read.
    """

    counts = sorted(stats.token_counts)
    measured = len(counts)
    seeds = inputs.manifest.get("seeds")

    return CheckReport(
        passed=failures.count == 0,
        split=split,
        tokenizer_repo=TOKENIZER_REPO,
        tokenizer_revision=TOKENIZER_REVISION,
        prompt_version=PROMPT_VERSION,
        token_limit=TOKEN_LIMIT,
        examples=stats.lines,
        examples_sha256=stats.sha256,
        manifest_sha256=inputs.manifest_sha256,
        games_sha256=inputs.games_sha256,
        examples_measured=measured,
        tokens_total=sum(counts),
        tokens_median=nearest_rank(counts, 50),
        tokens_p99=nearest_rank(counts, 99),
        tokens_longest=counts[-1] if counts else None,
        tokens_per_seed=sum(counts) / seeds if is_whole_number(seeds) and seeds > 0 else None,
        hold_share=stats.holds / measured if measured else None,
        examples_by_third_of_completed_game={
            "early": stats.by_third[0],
            "middle": stats.by_third[1],
            "late": stats.by_third[2],
        },
        failure_count=failures.count,
        failures=list(failures.stored),
    )


def nearest_rank(sorted_values: list[int], percent: int) -> int | None:
    """Return the value that percent% of the sorted values are at or below.

    This is a percentile. The report uses two:
    - the 50th (the median): a typical example's length; half are shorter;
    - the 99th: how long the long examples get, without depending on the
      single longest one.

    Nearest rank is one way to compute it: take the value at position
    ceil(percent% of n), counting from 1 (ceil means round up). For token
    counts [10, 20, 30, 40], so n = 4:
    - 50th: position ceil(0.50 * 4) = 2, so 20;
    - 99th: position ceil(0.99 * 4) = ceil(3.96) = 4, so 40.

    The result is always one of the values. Another common method averages
    two neighbours instead, giving a median of 25 here, which no example
    has; nearest rank is easier to check by hand.

    sorted_values must already be sorted, shortest first. Returns None for
    an empty list.
    """

    if not sorted_values:
        return None
    # ceil(percent * n / 100) in whole numbers: adding 99 before dividing by
    # 100 rounds up. Whole numbers avoid decimal rounding, which could
    # otherwise move the result by one position.
    rank = (percent * len(sorted_values) + 99) // 100
    # Positions count from 1, list indexes from 0, hence the - 1. max(..., 1)
    # keeps a 0th percentile at the first value instead of wrapping to the last.
    return sorted_values[max(rank, 1) - 1]


def write_report(run_dir: Path, report: CheckReport) -> None:
    """Write check-report.json and check-report.md into the run directory.

    check-report.json is for programs: the split check reads it to decide
    whether this run's token counts can be reused. check-report.md is the
    same result laid out for a person to read.

    Both are written whether the check passed or failed, replacing any
    earlier report, so the files always describe the latest check. Each file
    is written atomically: it is either the old file or the complete new
    one, never half written.
    """

    # The JSON is written first. It is the file other programs trust, so if
    # writing the .md then fails, the JSON already describes this check
    # rather than an older one.
    # json.dumps keeps the dataclass's field order (write_json_atomic would
    # sort the keys), so the file reads in CheckReport's groups.
    write_text_atomic(run_dir / REPORT_JSON_FILE, json.dumps(asdict(report), indent=2) + "\n")
    write_text_atomic(run_dir / REPORT_MARKDOWN_FILE, format_report_markdown(report))


def format_report_markdown(report: CheckReport) -> str:
    """Lay out a CheckReport as a short Markdown page.

    Missing measurements (None, when no example was measured) are shown as
    a dash.
    """

    def count(value: float | None) -> str:
        # Thousands separators: 98000000 becomes "98,000,000". Float values
        # (tokens_per_seed) are rounded to a whole number.
        return "—" if value is None else f"{value:,.0f}"

    hold_share = "—" if report.hold_share is None else f"{report.hold_share:.1%}"
    thirds = report.examples_by_third_of_completed_game
    lines = [
        f"# SFT dataset check: {report.split} — {'PASSED' if report.passed else 'FAILED'}",
        "",
        (
            f"Tokenizer {report.tokenizer_repo} @ {report.tokenizer_revision}, "
            f"{report.prompt_version}, token limit {report.token_limit:,}."
        ),
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Examples | {count(report.examples)} |",
        f"| Examples measured | {count(report.examples_measured)} |",
        f"| Tokens total | {count(report.tokens_total)} |",
        f"| Typical length (median) | {count(report.tokens_median)} |",
        f"| 99% are at or below | {count(report.tokens_p99)} |",
        f"| Longest | {count(report.tokens_longest)} |",
        f"| Tokens per seed | {count(report.tokens_per_seed)} |",
        f"| Hold share | {hold_share} |",
        "",
        "## Examples by third of completed game",
        "",
        "| Early | Middle | Late |",
        "|---|---|---|",
        f"| {count(thirds['early'])} | {count(thirds['middle'])} | {count(thirds['late'])} |",
        "",
        "Thirds are of each seat-game's own length, so a short game's thirds",
        "hold few turns.",
        "",
        f"## Failures ({report.failure_count:,})",
    ]
    lines.extend(format_failures_markdown(report.failures, REPORT_JSON_FILE))
    return "\n".join(lines) + "\n"


def format_failures_markdown(failures: list[str], json_file: str) -> list[str]:
    """Lay out a failure list for a Markdown report, one bullet per problem.

    Only the first MARKDOWN_FAILURES_SHOWN are shown, so the page stays
    readable; the JSON report next to it lists every one. With 150 problems:

        Showing the first 100 of 150. check-report.json lists all of them.

        - seed 0 (seat 0, turn 0): ...
        - ...

    Returns no lines when there are no failures. The split report uses it
    too, with its own JSON file's name.
    """

    if not failures:
        return []
    lines = [""]
    if len(failures) > MARKDOWN_FAILURES_SHOWN:
        lines += [
            (
                f"Showing the first {MARKDOWN_FAILURES_SHOWN} of {len(failures):,}. "
                f"{json_file} lists all of them."
            ),
            "",
        ]
    lines.extend(f"- {failure}" for failure in failures[:MARKDOWN_FAILURES_SHOWN])
    return lines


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
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
