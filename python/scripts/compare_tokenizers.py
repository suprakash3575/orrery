"""Check that the larger Qwen3 models' tokenizers turn dataset examples into the same tokens.

The dataset check counts tokens with one tokenizer only: the pinned
Qwen3-0.6B-Base one (orrery.llm.tokenizer). The trainer also trains
Qwen3-1.7B-Base and Qwen3-4B-Base, and each of those loads its own tokenizer. The token
counts, and the token limit they were checked against, hold for those models
only if their tokenizers turn the same text into exactly the same tokens.

For every example in the given run directories, this script builds the
training sequence (orrery.llm.sequence) with each tokenizer, and compares it
with the one the 0.6B tokenizer builds:
- the token IDs, one by one, not just how many there are;
- where the answer starts (first_answer_token);
- the end token, which tells the model to stop writing.

It prints one line per tokenizer and a verdict, and exits with status 0 if
every tokenizer agrees on every example, or 1 if any differs. Run it from the
python/ directory with the `llm` dependency group, on the pilot's sampled
runs:

    uv run --group llm python -m scripts.compare_tokenizers ../runs/o2/pilot/sampled/*
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from orrery.llm.models import Models
from orrery.llm.sequence import TrainingSequence, build_training_sequence
from orrery.llm.tokenizer import TOKENIZER_REPO, TOKENIZER_REVISION

# EXAMPLES_FILE is the file opponentcheck -dataset writes in each run
# directory, one example per line.
EXAMPLES_FILE = "examples.jsonl"

# OTHER_TOKENIZERS are the other models the trainer can load, each as
# (repository, revision), taken from Models so the pins exist in one place
# only. The revision is one exact upload on the Hugging Face Hub, as for
# TOKENIZER_REVISION: a later upload could split text differently, so the
# result is only meaningful for the uploads pinned in Models. Changing a pin
# there means running this check again.
OTHER_TOKENIZERS = Models.tokenizer_comparisons()

# DIFFERENCES_SHOWN is how many differing examples are named per tokenizer.
# The count always covers all of them; the names are only for a first look.
DIFFERENCES_SHOWN = 5


class CannotStart(Exception):
    """Raised when there is nothing to compare.

    For example, a run directory has no examples.jsonl, or the runs hold no
    examples at all. main() prints the reason and exits with status 1, so an
    empty input can never pass as "every tokenizer agrees".
    """


@dataclass(frozen=True)
class Example:
    """The parts of one dataset example this check needs."""

    # name identifies the example in messages, such as
    # "v2/examples.jsonl line 4 (seed 15, seat 2, turn 88)".
    name: str
    # board and move are the example's texts, exactly as opponentcheck wrote
    # them: the board the bot saw, and the move it made.
    board: str
    move: str


@dataclass
class Comparison:
    """How one tokenizer compares with the reference (the 0.6B one)."""

    # repo and revision name the tokenizer compared.
    repo: Optional[str]
    revision: Optional[str]
    # end_token is the tokenizer's end token as text, and end_token_id its
    # ID. Both are None if the tokenizer has no end token.
    end_token: Optional[str]
    end_token_id: Optional[int]
    # same_end_token is True if end_token_id equals the reference's.
    same_end_token: Optional[bool]
    # examples is how many examples were compared.
    examples: Optional[int]
    # differing names every example whose training sequence differs from the
    # reference's, in the order the examples were read. Empty when the end
    # tokens differ, because then no sequence is built (see compare).
    differing: list[str] = field(default_factory=list)

    @property
    def agrees(self) -> bool:
        """True if this tokenizer can stand in for the reference on these examples."""
        return self.same_end_token and not self.differing


def read_examples(run_dirs: Iterable[Path]) -> list[Example]:
    """Read every example of every run directory, in sorted directory order.

    The directories are sorted so that the output, including which differing
    examples are named first, is the same however the shell lists them.

    Raises CannotStart if a directory has no examples.jsonl, a line is not a
    JSON object with the fields needed, or there are no examples at all. The
    dataset check (check_sft_dataset) checks every field properly; this only
    needs enough to build and name each sequence.
    """

    examples: list[Example] = []
    for run_dir in sorted(set(run_dirs)):
        path = run_dir / EXAMPLES_FILE
        try:
            source = path.open(encoding="utf-8")
        except OSError as error:
            raise CannotStart(f"cannot read {path}: {error.strerror}") from error
        with source:
            # Line numbers start at 1, as an editor shows them.
            for number, line in enumerate(source, start=1):
                where = f"{run_dir.name}/{EXAMPLES_FILE} line {number}"
                try:
                    value = json.loads(line)
                    examples.append(
                        Example(
                            name=f"{where} (seed {value['seed']}, seat {value['seat']}, turn {value['turn']})",
                            board=value["board"],
                            move=value["move"],
                        )
                    )
                except (ValueError, TypeError, KeyError) as error:
                    raise CannotStart(f"{where} is not a readable example: {error!r}") from error
    if not examples:
        raise CannotStart("the run directories hold no examples")
    return examples


def compare(
    reference: Any,
    expected: Sequence[TrainingSequence],
    other: Any,
    repo: str,
    revision: str,
    examples: Sequence[Example],
) -> Comparison:
    """Compare one tokenizer with the reference, on every example.

    expected[i] is the reference's training sequence for examples[i], built
    once by the caller and reused for every tokenizer.

    The stages, in order:
    1. Compare the end tokens. If they differ, stop: every sequence ends with
       the end token, so every sequence would differ, and a tokenizer with no
       end token cannot build a sequence at all.
    2. Build each example's sequence with this tokenizer, and compare it
       with the reference's. TrainingSequence holds the token IDs and where
       the answer starts, so == compares both, ID by ID.

    The tokenizers are parameters, so tests can pass small stand-ins instead
    of downloading the real ones.
    """

    end_token_id = other.eos_token_id
    comparison = Comparison(
        repo=repo,
        revision=revision,
        end_token=other.eos_token,
        end_token_id=end_token_id,
        same_end_token=end_token_id is not None and end_token_id == reference.eos_token_id,
        examples=len(examples),
    )

    # Stage 1: the end token.
    if not comparison.same_end_token:
        return comparison

    # Stage 2: every example's sequence.
    for example, want in zip(examples, expected, strict=True):
        if build_training_sequence(other, example.board, example.move) != want:
            comparison.differing.append(example.name)
    return comparison


def format_comparison(comparison: Comparison) -> list[str]:
    """Lay out one comparison as terminal lines.

    For example:

        Qwen/Qwen3-1.7B-Base @ ea980cb0...: end token '<|endoftext|>' 151643; 0 of 1,440 examples differ
    """

    head = f"{comparison.repo} @ {comparison.revision}: end token {comparison.end_token!r} {comparison.end_token_id}"
    if not comparison.same_end_token:
        return [f"{head}; a different end token from {TOKENIZER_REPO}'s, so no example was compared"]
    lines = [f"{head}; {len(comparison.differing):,} of {comparison.examples:,} examples differ"]
    lines.extend(f"  differs: {name}" for name in comparison.differing[:DIFFERENCES_SHOWN])
    if len(comparison.differing) > DIFFERENCES_SHOWN:
        lines.append(f"  ... and {len(comparison.differing) - DIFFERENCES_SHOWN:,} more")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="+",
        help="dataset run directories, each holding an examples.jsonl",
    )
    arguments = parser.parse_args(argv)

    try:
        examples = read_examples(arguments.run_dirs)
    except CannotStart as error:
        print(f"compare_tokenizers: cannot start: {error}", file=sys.stderr)
        return 1

    # Imported here so that importing this script (as tests would) never
    # needs transformers; only a real run downloads the tokenizers.
    from transformers import AutoTokenizer

    from orrery.llm.tokenizer import load_tokenizer

    # The reference: the tokenizer the dataset check counted with. Its
    # sequences are built once and compared with each other tokenizer's.
    reference = load_tokenizer()
    expected = [build_training_sequence(reference, example.board, example.move) for example in examples]
    print(
        f"{TOKENIZER_REPO} @ {TOKENIZER_REVISION}: end token "
        f"{reference.eos_token!r} {reference.eos_token_id} (the reference)"
    )

    comparisons = []
    for repo, revision in OTHER_TOKENIZERS:
        other = AutoTokenizer.from_pretrained(repo, revision=revision)
        comparison = compare(reference, expected, other, repo, revision, examples)
        comparisons.append(comparison)
        print("\n".join(format_comparison(comparison)))

    if all(comparison.agrees for comparison in comparisons):
        print(f"PASSED: every tokenizer agrees on all {len(examples):,} examples")
        return 0
    print("FAILED: the token counts don't hold for every model size")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
