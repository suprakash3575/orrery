"""The split check's report: what split-report.json records, and how it is written.

check_sft_split.py decides whether a split passes. This module only lays out
and writes down what it found, as two files in the --out directory:

- split-report.json, for programs, such as a later step that reads the
  totals;
- split-report.md, the same result laid out for a person to read.

It takes plain values only (names, paths as text, numbers and failure
messages) and never imports check_sft_split. So the imports run one way:
check_sft_split imports this module, never the reverse. Two modules that
import each other fail to load in Python ("circular import").
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from orrery.jsonio import write_text_atomic

# The dataset check never imports this module or check_sft_split, so this
# import keeps the one-way order.
from scripts.check_sft_dataset import format_failures_markdown

# The files the split check writes into its --out directory.
SPLIT_REPORT_JSON_FILE = "split-report.json"
SPLIT_REPORT_MARKDOWN_FILE = "split-report.md"


@dataclass(frozen=True)
class LineupShare:
    """One row of the share table: how much of the split one lineup makes up.

    The plan shares out seeds, but the model learns from examples and their
    tokens. A seed can give many examples or few, and long boards or short
    ones, so the three shares can differ. One row, with made-up numbers:

        name                v2|random|random
        weight              4             (out of 30)
        planned_seed_share  0.1333        4 / 30
        examples            1,040         from its check-report.json
        example_share       0.13          1,040 / 8,000 examples in the split
        tokens              1,900,000     from its check-report.json
        token_share         0.1583        1,900,000 / 12,000,000 tokens in the split

    Every share is a fraction from 0 to 1, so 0.13 means 13%. The report
    turns them into percentages only when it writes the Markdown.
    """

    # name is the lineup's short label from the game mix, such as
    # "v2|random|random".
    name: str
    # weight is the lineup's planned share of seeds, out of the game mix's
    # total weight (30).
    weight: int
    # examples and tokens are the lineup's raw totals: its run's example
    # count and the sum of its training-sequence lengths. They are kept so
    # the training journal can record the real numbers, not only shares.
    examples: int
    tokens: int
    # planned_seed_share is weight / 30: the share of the split's seeds the
    # plan gave this lineup.
    planned_seed_share: float
    # example_share and token_share are this lineup's examples and tokens
    # divided by the whole split's. Each is None when the split's total is
    # 0, because a share of nothing has no value.
    example_share: float | None
    token_share: float | None


@dataclass(frozen=True)
class LineupRun:
    """Which run directory was matched to one lineup."""

    # name is the lineup's short label, such as "v2|random|random".
    name: str
    # directory is the run directory as given on the command line, such as
    # "runs/o2/train/v2-r-r". Text, not a Path, so it can be written to JSON.
    directory: str
    # examples_sha256 is the hex SHA-256 of the examples.jsonl this check
    # accepted for the lineup: its manifest's examples_sha256, which the check
    # compared with the file and with the run's check-report.json. The trainer
    # compares the file with this value, so a run directory swapped for
    # another checked run after this report was written is refused. None
    # when the manifest has no such value; the split has then failed.
    examples_sha256: str | None


@dataclass(frozen=True)
class SplitReport:
    """Everything split-report.json records, in the order it is written.

    The first group says what was checked, the middle group is the share
    table, and the last group lists the problems.
    """

    # passed is True only if no check found any problem.
    passed: bool
    # split is the split that was checked: "train" or "validation".
    split: str
    # tokenizer_repo, tokenizer_revision, prompt_version and token_limit are
    # how the tokens had to be counted. Every run's check-report.json had to
    # match these to be accepted, so they say what "current" meant.
    tokenizer_repo: str
    tokenizer_revision: str
    prompt_version: str
    token_limit: int
    # runs lists each lineup that has exactly one run, with its directory, in
    # game-mix order. A share can then be traced back to its folder.
    runs: list[LineupRun]
    # split_examples and split_tokens are the whole split's totals: the six
    # lineups added up. None, like shares, when a lineup has no accepted run.
    split_examples: int | None
    split_tokens: int | None
    # shares is one row per lineup, in game-mix order, or None when a lineup
    # has no accepted run (the failures say why).
    shares: list[LineupShare] | None
    # failure_count is how many problems were found, and failures lists
    # every one of them, in the order found.
    failure_count: int
    failures: list[str]


def write_split_report(out_dir: Path, report: SplitReport) -> None:
    """Write split-report.json and split-report.md into out_dir.

    out_dir is created if it does not exist yet: on the first check of a
    split, runs/o2/reports/train/ is not there.

    Both files are written whether the check passed or failed, replacing any
    earlier report, so they always describe the latest check. Each file is
    written atomically: it is either the old file or the complete new one,
    never half written.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    # The JSON is written first. It is the file other programs read, so if
    # writing the .md then fails, the JSON already describes this check.
    # json.dumps keeps the dataclass's field order (asdict turns the nested
    # rows into plain dictionaries too), so the file reads in its groups.
    write_text_atomic(out_dir / SPLIT_REPORT_JSON_FILE, json.dumps(asdict(report), indent=2) + "\n")
    write_text_atomic(out_dir / SPLIT_REPORT_MARKDOWN_FILE, format_split_report_markdown(report))


def format_split_report_markdown(report: SplitReport) -> str:
    """Lay out a SplitReport as a short Markdown page.

    For a split that passed, the page looks like this (made-up numbers, and
    only two of the six share rows):

        # SFT split check: train — PASSED

        Tokenizer Qwen/Qwen3-0.6B-Base @ da87bfb..., prompt-v1, token limit 24,576.

        ## Shares

        | Lineup | Planned share of seeds | Examples | Actual share of examples | ...
        |---|---|---|---|---|---|
        | v2 | 10.0% | 800 | 10.0% | 1,800,000 | 15.0% |
        | random | 20.0% | 1,600 | 20.0% | 800,000 | 6.7% |
        | Split total | 100.0% | 8,000 | 100.0% | 12,000,000 | 100.0% |

    A missing value (None) is shown as a dash.
    """

    lines = [
        f"# SFT split check: {report.split} — {'PASSED' if report.passed else 'FAILED'}",
        "",
        (
            f"Tokenizer {report.tokenizer_repo} @ {report.tokenizer_revision}, "
            f"{report.prompt_version}, token limit {report.token_limit:,}."
        ),
        "",
        "## Runs",
        "",
    ]
    if report.runs:
        lines += ["| Lineup | Directory |", "|---|---|"]
        lines.extend(f"| {table_cell(run.name)} | {table_cell(run.directory)} |" for run in report.runs)
    else:
        # The "did not finish" report written before the runs are checked
        # has no runs yet.
        lines.append("No run was matched to a lineup.")

    lines += ["", "## Shares", ""]
    if report.shares is None:
        lines.append(
            "Not worked out: the split's totals need an accepted run for every lineup. "
            "See the failures below."
        )
    else:
        lines += [
            (
                "| Lineup | Planned share of seeds | Examples | Actual share of examples "
                "| Tokens | Actual share of tokens |"
            ),
            "|---|---|---|---|---|---|",
        ]
        for row in report.shares:
            lines.append(
                f"| {table_cell(row.name)} | {percent(row.planned_seed_share)} "
                f"| {count(row.examples)} | {percent(row.example_share)} "
                f"| {count(row.tokens)} | {percent(row.token_share)} |"
            )
        # The total row. The planned shares are the weights out of 30, so
        # they add up to 100%. The actual shares add up to 100% unless the
        # split has nothing in it, when there is no share at all.
        planned_total = sum(row.planned_seed_share for row in report.shares)
        example_total = 1.0 if report.split_examples else None
        token_total = 1.0 if report.split_tokens else None
        lines += [
            (
                f"| Split total | {percent(planned_total)} | {count(report.split_examples)} "
                f"| {percent(example_total)} | {count(report.split_tokens)} | {percent(token_total)} |"
            ),
            "",
            "Planned and actual shares differ because games and boards differ in length.",
        ]

    lines += ["", f"## Failures ({report.failure_count:,})"]
    # Shown the same way as in check-report.md: the first ones, with a note
    # pointing to the JSON file when there are more.
    lines.extend(format_failures_markdown(report.failures, SPLIT_REPORT_JSON_FILE))
    return "\n".join(lines) + "\n"


def table_cell(text: str) -> str:
    """Make text safe to put in one Markdown table cell.

    A Markdown table uses "|" to separate its columns, and lineup names
    contain "|". Without a backslash in front, "v2|random|random" would
    spill into three columns; with it, the cell shows v2|random|random.
    """

    return text.replace("|", "\\|")


def percent(share: float | None) -> str:
    """Write a share from 0 to 1 as a percentage with one decimal place.

    Example: 0.1583 becomes "15.8%", and None becomes a dash.
    """

    return "—" if share is None else f"{share:.1%}"


def count(value: int | None) -> str:
    """Write a whole number with thousands separators.

    Example: 12000000 becomes "12,000,000", and None becomes a dash.
    """

    return "—" if value is None else f"{value:,}"
