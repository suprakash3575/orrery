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
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import NamedTuple, Sequence

from orrery.config import SeedRange

# Shared with the dataset check, so both read the same config and splits, and
# accept exactly the same run files. Importing it does not load transformers:
# only its load_tokenizer() does.
from scripts.check_sft_dataset import (
    DEFAULT_CONFIG,
    SPLITS,
    CannotStart,
    Failures,
    RunInputs,
    check_manifest,
    read_inputs,
)

# The opponent bots of the game mix, each in Go's canonical form: the agent
# type, then its settings sorted by name. That is how opponentcheck writes them
# into a manifest's opponent field, so they can be compared as plain text.
HEURISTIC_V2 = "heuristic-v2:candidates=4,enemy_bonus=1,margin=0.1"
# The same bot, but making a random move instead on half of its turns.
HEURISTIC_V2_EPSILON = "heuristic-v2:candidates=4,enemy_bonus=1,epsilon=0.5,margin=0.1"
RANDOM_V1 = "random-v1:launch_probability=0.3,max_fraction=0.8,min_fraction=0.2"


class Lineup(NamedTuple):
    """One lineup of the game mix: who the teacher plays against, and how much."""

    # name is a short label for failure messages and the report, such as
    # "random|v2|random": the full opponent text is too long to read there.
    name: str
    # opponent is the run manifest's opponent field for this lineup. A lineup
    # with three different seats is the three bots joined by "|", in the order
    # clockwise, opposite, counter-clockwise of the teacher's seat. A lineup
    # with the same bot in all three seats is that bot's text once: Go records
    # it that way.
    opponent: str
    # weight is this lineup's share of the split's seeds, out of
    # WEIGHT_TOTAL. Shares stay whole-number weights, never percentages, so
    # no share is ever rounded.
    weight: int


# GAME_MIX is the six opponent lineups the dataset is made from, each with its
# planned share of the split's seeds. Each lineup has exactly one run
# directory. The strong bot is moved through all three seats in the middle
# three lineups, so the model never learns that one seat is the dangerous one.
GAME_MIX = (
    Lineup("v2", HEURISTIC_V2, 3),
    Lineup("v2|random|random", f"{HEURISTIC_V2}|{RANDOM_V1}|{RANDOM_V1}", 4),
    Lineup("random|v2|random", f"{RANDOM_V1}|{HEURISTIC_V2}|{RANDOM_V1}", 4),
    Lineup("random|random|v2", f"{RANDOM_V1}|{RANDOM_V1}|{HEURISTIC_V2}", 4),
    Lineup("v2-epsilon", HEURISTIC_V2_EPSILON, 9),
    Lineup("random", RANDOM_V1, 6),
)

# WEIGHT_TOTAL is what the game mix's weights add up to: 30.
WEIGHT_TOTAL = sum(lineup.weight for lineup in GAME_MIX)

# The files this check writes into the --out directory.
SPLIT_REPORT_JSON_FILE = "split-report.json"
SPLIT_REPORT_MARKDOWN_FILE = "split-report.md"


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


def check_split(run_dirs: list[Path], split: str, out_dir: Path, config_path: Path) -> bool:
    """Check every run directory of one split together; return whether all passed.

    Raises CannotStart, and writes no report, if the runs or the config
    cannot be read.
    """

    failures = Failures()

    # Read every run and check its manifest on its own. Any unreadable run
    # stops the check before a report exists.
    runs = read_runs(run_dirs, split, config_path, failures)

    # Match each run to its game-mix lineup: exactly one run per lineup.
    runs_by_lineup = check_lineups(runs, failures)

    # The functions still to come, in order:
    # - check the seed ranges lie inside the split and do not overlap;
    # - check every seed has one completed game per seat;
    # - check each check-report.json is current, and take its token counts;
    # - work out each lineup's planned and actual shares;
    # - write split-report.json and split-report.md into out_dir.
    raise NotImplementedError("6.5 step 4")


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="+",
        help="every dataset run directory of the split, one per game-mix lineup",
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

    try:
        passed = check_split(arguments.run_dirs, arguments.split, arguments.out, arguments.config)
    except CannotStart as error:
        # No report was written: there was nothing to check.
        print(f"check_sft_split: cannot start: {error}", file=sys.stderr)
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
